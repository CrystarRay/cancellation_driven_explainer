from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import load_config, load_dataset, resolve_path, target_from_id
from .dependency import compare_profiles, deletion_profile, select_profile_events
from .metrics import compare_traces
from .model import FrozenTGAT, sha256_file
from .overlay import RetimedNeighborFinder
from .probes import find_root_boundary_probe
from .summarize import distribution_record, proportion_record
from .trace import full_occurrence_signature, trace_receptive_field


def matched_selection_key(seed: int, dataset: str, target_id: int, root_side: str) -> str:
    """Outcome- and K-independent priority for a matched target/root tuple."""
    token = f"{seed}:{dataset}:{target_id}:{root_side}".encode("utf-8")
    return hashlib.sha256(token).hexdigest()


def select_matched_probes(
    events,
    finder,
    *,
    dataset: str,
    seed: int,
    test_start_ratio: float,
    target_count: int,
    k_values: tuple[int, ...] = (5, 10, 20),
):
    if tuple(sorted(set(k_values))) != k_values:
        raise ValueError("k_values must be unique and increasing")
    start_id = max(1, int(len(events) * test_start_ratio) + 1)
    admissible = []
    rejection_counts = {str(k): {} for k in k_values}
    tuple_attempts = 0
    for target_id in range(start_id, len(events) + 1):
        target = target_from_id(events, target_id)
        for side in ("source", "destination"):
            tuple_attempts += 1
            probes = {}
            for k in k_values:
                probe = find_root_boundary_probe(
                    finder,
                    target,
                    k,
                    events=events,
                    root_sides=(side,),
                    rejection_counts=rejection_counts[str(k)],
                )
                if probe is None:
                    break
                probes[k] = probe
            if len(probes) != len(k_values):
                continue
            key = matched_selection_key(seed, dataset, target_id, side)
            context_node = probes[k_values[0]].context_node
            if any(probe.context_node != context_node for probe in probes.values()):
                raise RuntimeError("Matched root side produced inconsistent context nodes")
            admissible.append((key, context_node, target_id, side, probes))

    # Preserve the existing context-diverse estimand while requiring the exact
    # same (target, root_side) to be admissible at every K.
    by_context = {}
    for row in admissible:
        key, context_node = row[0], row[1]
        if context_node not in by_context or key < by_context[context_node][0]:
            by_context[context_node] = row
    ranked = sorted(by_context.values(), key=lambda row: row[0])
    selected = ranked[:target_count]
    manifest = {
        "method": "same-target-root-admissible-all-k-sha256-priority-one-case-per-context-node",
        "selection_key_contract": "sha256(seed:dataset:target_event_id:root_side); K excluded",
        "seed": seed,
        "k_values": list(k_values),
        "test_start_event_id": start_id,
        "screened_target_count": len(events) - start_id + 1,
        "screened_target_root_tuple_count": tuple_attempts,
        "matched_admissible_tuple_count": len(admissible),
        "distinct_valid_context_count": len(ranked),
        "rejection_counts_by_k": rejection_counts,
        "selected_count": len(selected),
        "selected": [
            {
                "selection_sha256": key,
                "target_event_id": target_id,
                "root_side": side,
                "context_node": context_node,
                "probes_by_k": {str(k): probes[k].to_dict() for k in k_values},
            }
            for key, context_node, target_id, side, probes in selected
        ],
    }
    return [{k: row[4][k] for k in k_values} for row in selected], manifest


def union_event_panel(panels_by_k: dict[int, list[int]]) -> list[int]:
    union = []
    seen = set()
    for k in sorted(panels_by_k):
        for event_id in panels_by_k[k]:
            event_id = int(event_id)
            if event_id not in seen:
                seen.add(event_id)
                union.append(event_id)
    return union


def dependency_excess(comparisons: dict) -> float:
    return float(
        comparisons["crossing"]["normalized_l1"]
        - max(
            comparisons["outside_control"]["normalized_l1"],
            comparisons["inside_control"]["normalized_l1"],
        )
    )


def _condition_times(probe):
    return {
        "outside_control": probe.outside_control_time,
        "crossing_outside": probe.crossing_outside_time,
        "crossing_inside": probe.crossing_inside_time,
        "inside_control": probe.inside_control_time,
    }


def summarize_matched_cases(cases: list[dict], k_values: tuple[int, ...], seed: int) -> dict:
    by_k = {}
    for k in k_values:
        values = [case["per_k"][str(k)]["dependency_excess"] for case in cases]
        passed = sum(value >= 0.1 for value in values)
        by_k[str(k)] = {
            "dependency_excess": distribution_record(values, seed + k),
            "case_gate_dependency_excess_gte_0_1": proportion_record(passed, len(values)),
        }
    paired = {}
    for left, right in zip(k_values, k_values[1:]):
        name = f"k{right}_minus_k{left}"
        values = [
            case["per_k"][str(right)]["dependency_excess"]
            - case["per_k"][str(left)]["dependency_excess"]
            for case in cases
        ]
        paired[name] = distribution_record(values, seed + left * 100 + right)
    if len(k_values) > 2:
        left, right = k_values[0], k_values[-1]
        paired[f"k{right}_minus_k{left}"] = distribution_record(
            [
                case["per_k"][str(right)]["dependency_excess"]
                - case["per_k"][str(left)]["dependency_excess"]
                for case in cases
            ],
            seed + left * 100 + right,
        )
    patterns = {}
    for case in cases:
        pattern = "->".join(
            "pass" if case["per_k"][str(k)]["case_gate_passed"] else "fail"
            for k in k_values
        )
        patterns[pattern] = patterns.get(pattern, 0) + 1
    return {
        "case_gate_threshold": "dependency_normalized_l1_excess_over_max_control >= 0.1",
        "by_k": by_k,
        "paired_dependency_excess_deltas": paired,
        "gate_pattern_counts": patterns,
    }


def _rebuild_selected_probes(events, finder, manifest: dict, k_values: tuple[int, ...]):
    selected = []
    for row in manifest["selected"]:
        target = target_from_id(events, int(row["target_event_id"]))
        probes = {}
        for k in k_values:
            probe = find_root_boundary_probe(
                finder, target, k, events=events, root_sides=(row["root_side"],)
            )
            if probe is None or probe.to_dict() != row["probes_by_k"][str(k)]:
                raise RuntimeError(
                    f"Frozen matched probe identity failed for target={target.event_id}, side={row['root_side']}, K={k}"
                )
            probes[k] = probe
        expected_key = matched_selection_key(
            int(manifest["seed"]), str(manifest.get("dataset", "wikipedia")), target.event_id, row["root_side"]
        )
        # Older/pre-release manifests may omit dataset; selected rows still
        # carry the authoritative key, so reject a mismatch only when present.
        if "dataset" in manifest and expected_key != row["selection_sha256"]:
            raise RuntimeError("Frozen K-independent selection key mismatch")
        selected.append(probes)
    return selected


def run_matched_k(
    config_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    case_limit: int | None = None,
) -> dict:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    data = load_dataset(config, repository_root)
    matched_config = config["matched_k"]
    k_values = tuple(int(k) for k in matched_config.get("k_values", (5, 10, 20)))
    manifest_file = resolve_path(manifest_path, repository_root)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if tuple(manifest["k_values"]) != k_values:
        raise RuntimeError("Manifest K values differ from config")

    models = {}
    for k in k_values:
        k_config = copy.deepcopy(config)
        k_config["model"]["num_neighbors"] = k
        models[k] = FrozenTGAT(data, k_config, repository_root)
    base_finder = models[k_values[0]].neighbor_finder
    selected = _rebuild_selected_probes(data.events, base_finder, manifest, k_values)
    if case_limit is not None:
        if case_limit <= 0:
            raise ValueError("case_limit must be positive")
        selected = selected[:case_limit]

    identities = {}
    first_target = selected[0][k_values[0]].target
    for k, model in models.items():
        base = model.logit(first_target)
        overlay = RetimedNeighborFinder(model.neighbor_finder)
        observed = model.logit(first_target, neighbor_finder=overlay)
        base_trace = trace_receptive_field(
            model.neighbor_finder, first_target, num_layers=model.num_layers, num_neighbors=k
        )
        overlay_trace = trace_receptive_field(
            overlay, first_target, num_layers=model.num_layers, num_neighbors=k
        )
        identities[str(k)] = {
            "logit_absolute_error": abs(base - observed),
            "trace_exact_match": full_occurrence_signature(base_trace)
            == full_occurrence_signature(overlay_trace),
        }
        if identities[str(k)]["logit_absolute_error"] > 1e-6 or not identities[str(k)]["trace_exact_match"]:
            raise RuntimeError(f"K={k} no-op identity failed")

    cases = []
    maximum = int(matched_config.get("maximum_profile_events_per_k", 20))
    for probes in selected:
        traces_by_k = {}
        conditions_by_k = {}
        comparisons_by_k = {}
        panels_by_k = {}
        for k in k_values:
            probe, model = probes[k], models[k]
            traces, conditions = {}, {}
            for name, timestamp in _condition_times(probe).items():
                finder = RetimedNeighborFinder(model.neighbor_finder, {probe.retimed_event_id: timestamp})
                trace = trace_receptive_field(
                    finder, probe.target, num_layers=model.num_layers, num_neighbors=k
                )
                logit = model.logit(probe.target, neighbor_finder=finder)
                traces[name] = trace
                conditions[name] = {
                    "retimed_timestamp": timestamp,
                    "logit": logit,
                    "probability": 1.0 / (1.0 + math.exp(-logit)),
                    "occurrence_count": len(trace),
                    "unique_event_count": len({row.event_id for row in trace}),
                }
            comparisons = {}
            for name, left, right in (
                ("outside_control", "outside_control", "crossing_outside"),
                ("crossing", "crossing_outside", "crossing_inside"),
                ("inside_control", "crossing_inside", "inside_control"),
            ):
                comparisons[name] = compare_traces(traces[left], traces[right])
                comparisons[name]["absolute_logit_change"] = abs(
                    conditions[right]["logit"] - conditions[left]["logit"]
                )
            panels_by_k[k] = select_profile_events(
                list(traces.values()),
                maximum,
                required_event_ids=(probe.retimed_event_id, probe.displaced_event_id),
            )
            traces_by_k[k] = traces
            conditions_by_k[k] = conditions
            comparisons_by_k[k] = comparisons

        union_panel = union_event_panel(panels_by_k)
        per_k = {}
        for k in k_values:
            probe, model = probes[k], models[k]
            raw_profiles, baseline_errors = {}, {}
            for name, timestamp in _condition_times(probe).items():
                baseline, effects = deletion_profile(
                    model,
                    probe.target,
                    model.neighbor_finder,
                    {probe.retimed_event_id: timestamp},
                    union_panel,
                )
                baseline_errors[name] = abs(baseline - conditions_by_k[k][name]["logit"])
                raw_profiles[name] = effects
            if max(baseline_errors.values(), default=0.0) > 1e-6:
                raise RuntimeError(f"K={k} profile baseline identity failed: {baseline_errors}")
            profile_comparisons = {
                "outside_control": compare_profiles(
                    raw_profiles["outside_control"], raw_profiles["crossing_outside"]
                ),
                "crossing": compare_profiles(
                    raw_profiles["crossing_outside"], raw_profiles["crossing_inside"]
                ),
                "inside_control": compare_profiles(
                    raw_profiles["crossing_inside"], raw_profiles["inside_control"]
                ),
            }
            excess = dependency_excess(profile_comparisons)
            per_k[str(k)] = {
                "probe": probe.to_dict(),
                "conditions": conditions_by_k[k],
                "comparisons": comparisons_by_k[k],
                "k_specific_top20_panel": panels_by_k[k],
                "dependency_profile": {
                    "event_ids": union_panel,
                    "event_selection": "union-of-three-k-specific-top20-panels",
                    "deletion_semantics": "filter-before-recent-k-with-backfill",
                    "baseline_identity_absolute_errors": baseline_errors,
                    "effects": {
                        name: {str(event_id): value for event_id, value in effects.items()}
                        for name, effects in raw_profiles.items()
                    },
                    "comparisons": profile_comparisons,
                },
                "dependency_excess": excess,
                "case_gate_passed": excess >= 0.1,
            }
        deltas = {}
        transitions = {}
        for left, right in zip(k_values, k_values[1:]):
            name = f"k{right}_minus_k{left}"
            deltas[name] = per_k[str(right)]["dependency_excess"] - per_k[str(left)]["dependency_excess"]
            transitions[f"k{left}_to_k{right}"] = (
                f"{'pass' if per_k[str(left)]['case_gate_passed'] else 'fail'}->"
                f"{'pass' if per_k[str(right)]['case_gate_passed'] else 'fail'}"
            )
        if len(k_values) > 2:
            left, right = k_values[0], k_values[-1]
            deltas[f"k{right}_minus_k{left}"] = (
                per_k[str(right)]["dependency_excess"]
                - per_k[str(left)]["dependency_excess"]
            )
            transitions[f"k{left}_to_k{right}"] = (
                f"{'pass' if per_k[str(left)]['case_gate_passed'] else 'fail'}->"
                f"{'pass' if per_k[str(right)]['case_gate_passed'] else 'fail'}"
            )
        cases.append(
            {
                "target_event_id": probes[k_values[0]].target.event_id,
                "root_side": probes[k_values[0]].root_side,
                "union_panel": union_panel,
                "union_panel_size": len(union_panel),
                "per_k": per_k,
                "paired_dependency_excess_deltas": deltas,
                "gate_transitions": transitions,
            }
        )

    paths = config["paths"]
    result = {
        "status": "matched_k_robustness",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path).resolve()),
        "seed": seed,
        "k_values": list(k_values),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": str(models[k_values[0]].device),
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "assets": {
            "events_sha256": sha256_file(repository_root / paths["events"]),
            "node_features_sha256": sha256_file(repository_root / paths["node_features"]),
            "edge_features_sha256": sha256_file(repository_root / paths["edge_features"]),
            "checkpoint_sha256": models[k_values[0]].checkpoint_sha256,
        },
        "selection_manifest_sha256": sha256_file(manifest_file),
        "frozen_selected_count": int(manifest["selected_count"]),
        "executed_case_count": len(cases),
        "case_limit": case_limit,
        "identity_gates_by_k": identities,
        "panel_contract": {
            "per_k_maximum": maximum,
            "shared_panel": "stable union of K=5,10,20 panels",
            "maximum_union_size": maximum * len(k_values),
        },
        "summary": summarize_matched_cases(cases, k_values, seed),
        "cases": cases,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    result["output_path"] = str(destination.resolve())
    return result
