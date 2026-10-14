from __future__ import annotations

import json
import math
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import load_config, load_dataset, resolve_path
from .dependency import compare_profiles, deletion_profile, select_profile_events
from .metrics import compare_traces
from .model import FrozenTGAT, sha256_file
from .overlay import RetimedNeighborFinder
from .selection import select_boundary_probes
from .summarize import summarize_cases
from .trace import full_occurrence_signature, trace_receptive_field


def _condition_times(probe):
    return {
        "outside_control": probe.outside_control_time,
        "crossing_outside": probe.crossing_outside_time,
        "crossing_inside": probe.crossing_inside_time,
        "inside_control": probe.inside_control_time,
    }


def _build_dependency_profile(
    frozen, target, probe, condition_traces, condition_rows, maximum_events
):
    all_trace_events = {
        row.event_id for trace in condition_traces.values() for row in trace
    }
    event_ids = select_profile_events(
        list(condition_traces.values()),
        maximum_events,
        required_event_ids=(probe.retimed_event_id, probe.displaced_event_id),
    )
    raw_profiles = {}
    baseline_errors = {}
    for name, timestamp in _condition_times(probe).items():
        baseline, effects = deletion_profile(
            frozen,
            target,
            frozen.neighbor_finder,
            {probe.retimed_event_id: timestamp},
            event_ids,
        )
        baseline_errors[name] = abs(baseline - condition_rows[name]["logit"])
        raw_profiles[name] = {str(key): value for key, value in effects.items()}
    if max(baseline_errors.values(), default=0.0) > 1e-6:
        raise RuntimeError(f"Dependency profile baseline identity failed: {baseline_errors}")
    return {
        "event_ids": event_ids,
        "event_selection": "retimed-and-displaced-required-then-highest-occurrence-multiplicity",
        "trace_union_event_count": len(all_trace_events),
        "event_panel_coverage": len(set(event_ids) & all_trace_events) / len(all_trace_events),
        "deletion_semantics": "filter-before-recent-k-with-backfill",
        "baseline_identity_absolute_errors": baseline_errors,
        "effects": raw_profiles,
        "comparisons": {
            "outside_control": compare_profiles(
                {int(k): v for k, v in raw_profiles["outside_control"].items()},
                {int(k): v for k, v in raw_profiles["crossing_outside"].items()},
            ),
            "crossing": compare_profiles(
                {int(k): v for k, v in raw_profiles["crossing_outside"].items()},
                {int(k): v for k, v in raw_profiles["crossing_inside"].items()},
            ),
            "inside_control": compare_profiles(
                {int(k): v for k, v in raw_profiles["crossing_inside"].items()},
                {int(k): v for k, v in raw_profiles["inside_control"].items()},
            ),
        },
    }


def run(config_path: str | Path, output_path: str | Path | None = None) -> dict:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    data = load_dataset(config, repository_root)
    frozen = FrozenTGAT(data, config, repository_root)
    pilot = config["pilot"]
    target_count = int(pilot["target_count"])
    selected_probes, selection_manifest = select_boundary_probes(
        data.events,
        frozen.neighbor_finder,
        dataset=data.name,
        seed=seed,
        test_start_ratio=float(pilot["test_start_ratio"]),
        target_count=target_count,
        k=frozen.num_neighbors,
    )
    frozen_manifest_path = pilot.get("selection_manifest")
    frozen_manifest_sha256 = None
    if frozen_manifest_path:
        manifest_path = resolve_path(frozen_manifest_path, repository_root)
        frozen_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if frozen_manifest != selection_manifest:
            raise RuntimeError("Recomputed structural selection differs from frozen manifest")
        frozen_manifest_sha256 = sha256_file(manifest_path)
    if not selected_probes:
        raise RuntimeError("No valid root boundary probe found in the test frame")
    if bool(pilot.get("require_target_count", False)) and len(selected_probes) != target_count:
        raise RuntimeError(
            f"Only {len(selected_probes)} context-diverse valid cases found; requested {target_count}"
        )

    # Global no-op identity: this detects accidental sampler-semantic drift.
    identity_target = selected_probes[0].target
    base_logit = frozen.logit(identity_target)
    identity_overlay = RetimedNeighborFinder(frozen.neighbor_finder)
    overlay_logit = frozen.logit(identity_target, neighbor_finder=identity_overlay)
    base_trace = trace_receptive_field(
        frozen.neighbor_finder,
        identity_target,
        num_layers=frozen.num_layers,
        num_neighbors=frozen.num_neighbors,
    )
    overlay_trace = trace_receptive_field(
        identity_overlay,
        identity_target,
        num_layers=frozen.num_layers,
        num_neighbors=frozen.num_neighbors,
    )
    identity = {
        "target_event_id": identity_target.event_id,
        "logit_absolute_error": abs(base_logit - overlay_logit),
        "trace_exact_match": full_occurrence_signature(base_trace)
        == full_occurrence_signature(overlay_trace),
    }
    if identity["logit_absolute_error"] > 1e-6 or not identity["trace_exact_match"]:
        raise RuntimeError(f"No-op overlay identity gate failed: {identity}")

    cases = []
    traces_by_case = []
    probes_by_case = []
    for probe in selected_probes:
        target = probe.target
        condition_rows = {}
        condition_traces = {}
        for name, timestamp in _condition_times(probe).items():
            finder = RetimedNeighborFinder(
                frozen.neighbor_finder, {probe.retimed_event_id: timestamp}
            )
            trace = trace_receptive_field(
                finder,
                target,
                num_layers=frozen.num_layers,
                num_neighbors=frozen.num_neighbors,
            )
            logit = frozen.logit(target, neighbor_finder=finder)
            condition_traces[name] = trace
            condition_rows[name] = {
                "retimed_timestamp": timestamp,
                "logit": logit,
                "probability": 1.0 / (1.0 + math.exp(-logit)),
                "occurrence_count": len(trace),
                "unique_event_count": len({row.event_id for row in trace}),
            }
        comparisons = {
            "outside_control": compare_traces(
                condition_traces["outside_control"], condition_traces["crossing_outside"]
            ),
            "crossing": compare_traces(
                condition_traces["crossing_outside"], condition_traces["crossing_inside"]
            ),
            "inside_control": compare_traces(
                condition_traces["crossing_inside"], condition_traces["inside_control"]
            ),
        }
        for pair_name, left, right in (
            ("outside_control", "outside_control", "crossing_outside"),
            ("crossing", "crossing_outside", "crossing_inside"),
            ("inside_control", "crossing_inside", "inside_control"),
        ):
            comparisons[pair_name]["absolute_logit_change"] = abs(
                condition_rows[right]["logit"] - condition_rows[left]["logit"]
            )

        cases.append(
            {
                "probe": probe.to_dict(),
                "conditions": condition_rows,
                "comparisons": comparisons,
                "dependency_profile": None,
            }
        )
        traces_by_case.append(condition_traces)
        probes_by_case.append(probe)
        if len(cases) == target_count:
            break
    profile_count = min(int(pilot.get("profile_case_count", len(cases))), len(cases))
    profile_rng = np.random.default_rng(seed + 1)
    profile_indices = sorted(
        int(value)
        for value in profile_rng.choice(len(cases), size=profile_count, replace=False)
    )
    for case_index in profile_indices:
        probe = probes_by_case[case_index]
        cases[case_index]["dependency_profile"] = _build_dependency_profile(
            frozen,
            probe.target,
            probe,
            traces_by_case[case_index],
            cases[case_index]["conditions"],
            int(pilot["maximum_profile_events"]),
        )

    paths = config["paths"]
    result = {
        "status": "candidate_evidence",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path).resolve()),
        "seed": seed,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": str(frozen.device),
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "assets": {
            "events_sha256": sha256_file(repository_root / paths["events"]),
            "node_features_sha256": sha256_file(repository_root / paths["node_features"]),
            "edge_features_sha256": sha256_file(repository_root / paths["edge_features"]),
            "checkpoint_sha256": frozen.checkpoint_sha256,
        },
        "identity_gate": identity,
        "requested_target_count": target_count,
        "selection_manifest": selection_manifest,
        "frozen_selection_manifest_sha256": frozen_manifest_sha256,
        "valid_case_count": len(cases),
        "profile_sampling": {
            "method": "uniform-without-replacement-from-valid-cases",
            "seed": seed + 1,
            "case_indices": profile_indices,
            "count": profile_count,
        },
        "summary": summarize_cases(cases, seed),
        "cases": cases,
    }
    destination = Path(output_path) if output_path else (
        repository_root
        / "explore_outputs/tgnn_mechanism_discovery/results/sampling_cliff_smoke.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    result["output_path"] = str(destination.resolve())
    return result
