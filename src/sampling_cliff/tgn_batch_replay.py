from __future__ import annotations

import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import load_config, load_dataset, resolve_path, target_from_id
from .model import _load_qiea_classes, build_neighbor_finder, sha256_file
from .tgn_replay import (
    FrozenTGNReplay,
    _state_difference,
    memory_backup_max_error,
)


def _selection_hash(
    seed: int, dataset: str, target_event_id: int, dropped_event_id: int
) -> str:
    value = f"{seed}:{dataset}:{target_event_id}:{dropped_event_id}".encode()
    return hashlib.sha256(value).hexdigest()


def select_tgn_replay_cases(
    events,
    neighbor_finder,
    *,
    dataset: str,
    seed: int,
    count: int,
    test_start_ratio: float,
    num_neighbors: int,
    maximum_event_gap: int,
) -> dict[str, Any]:
    """Hash-select context-diverse cases using structure only."""

    start_id = max(1, int(len(events) * test_start_ratio) + 1)
    candidates = []
    rejection_counts = {
        "no_visible_first_hop_history": 0,
        "invalid_event_order": 0,
        "event_gap_above_limit": 0,
    }
    for target_event_id in range(start_id, len(events) + 1):
        target = events.iloc[target_event_id - 1]
        visible = []
        for side_order, (root_side, context_node) in enumerate(
            (("source", int(target["u"])), ("destination", int(target["i"])))
        ):
            _, event_ids, timestamps = neighbor_finder.get_temporal_neighbor(
                np.asarray([context_node], dtype=np.int64),
                np.asarray([float(target["ts"])], dtype=np.float64),
                num_neighbors=num_neighbors,
            )
            for event_id, timestamp in zip(event_ids[0], timestamps[0]):
                if int(event_id) > 0:
                    visible.append(
                        (float(timestamp), int(event_id), -side_order, root_side, context_node)
                    )
        if not visible:
            rejection_counts["no_visible_first_hop_history"] += 1
            continue
        _, dropped_event_id, _, root_side, context_node = max(visible)
        if dropped_event_id >= target_event_id:
            rejection_counts["invalid_event_order"] += 1
            continue
        event_gap = target_event_id - dropped_event_id
        if event_gap > maximum_event_gap:
            rejection_counts["event_gap_above_limit"] += 1
            continue
        candidates.append(
            {
                "selection_sha256": _selection_hash(
                    seed, dataset, target_event_id, dropped_event_id
                ),
                "target_event_id": target_event_id,
                "dropped_event_id": dropped_event_id,
                "root_side": root_side,
                "context_node": context_node,
                "event_gap": event_gap,
                "target_timestamp": float(target["ts"]),
                "dropped_timestamp": float(events.iloc[dropped_event_id - 1]["ts"]),
            }
        )

    # At most one case per selected root node prevents a few high-activity
    # contexts from dominating the pilot. Hash priority is outcome-blind.
    by_context: dict[int, dict[str, Any]] = {}
    for row in candidates:
        current = by_context.get(row["context_node"])
        if current is None or row["selection_sha256"] < current["selection_sha256"]:
            by_context[row["context_node"]] = row
    ranked = sorted(by_context.values(), key=lambda row: row["selection_sha256"])
    selected = ranked[:count]
    return {
        "method": "most-recent-visible-first-hop-event-then-sha256-priority-one-case-per-context",
        "seed": seed,
        "test_start_event_id": start_id,
        "screened_target_count": len(events) - start_id + 1,
        "maximum_event_gap": maximum_event_gap,
        "eligible_target_count": len(candidates),
        "distinct_eligible_context_count": len(ranked),
        "rejection_counts": rejection_counts,
        "selected_count": len(selected),
        "selected": selected,
    }


def build_selection_manifest(config_path: str | Path) -> dict[str, Any]:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    data = load_dataset(config, repository_root)
    qiea_root = resolve_path(config["paths"]["qiea_root"], repository_root)
    neighbor_class, _ = _load_qiea_classes(qiea_root)
    neighbor_finder = build_neighbor_finder(data.events, neighbor_class)
    pilot = config["pilot"]
    return select_tgn_replay_cases(
        data.events,
        neighbor_finder,
        dataset=data.name,
        seed=int(config["seed"]),
        count=int(pilot["target_count"]),
        test_start_ratio=float(pilot["test_start_ratio"]),
        num_neighbors=int(config["model"]["num_neighbors"]),
        maximum_event_gap=int(pilot["maximum_event_gap"]),
    )


def _batch_boundary(event_id: int, batch_size: int) -> int:
    return ((event_id - 1) // batch_size) * batch_size + 1


def _build_requested_snapshots(
    replay: FrozenTGNReplay,
    requested_boundaries: set[int],
    max_target_event_id: int,
) -> dict[int, Any]:
    replay.reset_memory()
    replay.set_neighbor_finder(replay.base_neighbor_finder)
    replay.model.forbidden_memory_update = False
    snapshots = {}
    with torch.no_grad():
        for boundary in range(1, max_target_event_id + 1, replay.batch_size):
            if boundary in requested_boundaries:
                snapshots[boundary] = replay.backup_memory()
            stop = min(boundary + replay.batch_size, max_target_event_id)
            replay.replay_range(
                boundary,
                stop,
                neighbor_finder=replay.base_neighbor_finder,
            )
    missing = requested_boundaries - set(snapshots)
    if missing:
        raise RuntimeError(f"Failed to create requested snapshots: {sorted(missing)}")
    return snapshots


def _classify(original: float, frozen: float, chronological: float, tolerance: float) -> str:
    frozen_effect = frozen - original
    total_effect = chronological - original
    increment = chronological - frozen
    if abs(frozen_effect) <= tolerance:
        return "neighborhood_null"
    if frozen_effect * total_effect < 0 and abs(total_effect) > tolerance:
        return "direction_reversal"
    if abs(total_effect) + tolerance < abs(frozen_effect):
        return "compensation"
    if abs(total_effect) > abs(frozen_effect) + tolerance:
        return "amplification"
    if abs(increment) <= tolerance:
        return "memory_neutral"
    return "approximately_equal_magnitude"


def _prospective_summary(cases: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    increments = np.asarray(
        [case["contrasts"]["memory_replay_increment"] for case in cases]
    )
    absolute = np.abs(increments)
    rng = np.random.default_rng(seed)
    bootstrap_medians = np.median(
        rng.choice(absolute, size=(20_000, len(absolute)), replace=True), axis=1
    )
    classifications: dict[str, int] = {}
    for case in cases:
        label = case["classification"]
        classifications[label] = classifications.get(label, 0) + 1
    return {
        "case_count": len(cases),
        "classifications": classifications,
        "material_increment_count_at_0_01": int(np.count_nonzero(absolute > 0.01)),
        "median_absolute_memory_replay_increment": float(np.median(absolute)),
        "median_absolute_increment_bootstrap_95_interval": [
            float(value) for value in np.quantile(bootstrap_medians, [0.025, 0.975])
        ],
    }


def run_tgn_batch_replay(
    config_path: str | Path, output_path: str | Path | None = None
) -> dict[str, Any]:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    data = load_dataset(config, repository_root)

    manifest_path = resolve_path(
        config["pilot"]["selection_manifest"], repository_root
    )
    frozen_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recomputed_manifest = build_selection_manifest(config_path)
    if frozen_manifest != recomputed_manifest:
        raise RuntimeError("Recomputed structural selection differs from frozen manifest")
    expected_count = int(config["pilot"]["target_count"])
    if frozen_manifest["selected_count"] != expected_count:
        raise RuntimeError("Frozen manifest does not contain the requested case count")

    replay = FrozenTGNReplay(data, config, repository_root)
    boundaries = set()
    for row in frozen_manifest["selected"]:
        boundaries.add(_batch_boundary(row["target_event_id"], replay.batch_size))
        boundaries.add(_batch_boundary(row["dropped_event_id"], replay.batch_size))
    snapshots = _build_requested_snapshots(
        replay,
        boundaries,
        max(row["target_event_id"] for row in frozen_manifest["selected"]),
    )

    tolerance = float(config["pilot"]["identity_tolerance"])
    classification_tolerance = float(config["pilot"]["classification_tolerance"])
    cases = []
    for selection in frozen_manifest["selected"]:
        target_event_id = int(selection["target_event_id"])
        dropped_event_id = int(selection["dropped_event_id"])
        target_boundary = _batch_boundary(target_event_id, replay.batch_size)
        dropped_boundary = _batch_boundary(dropped_event_id, replay.batch_size)
        target = target_from_id(data.events, target_event_id)
        dropped = {dropped_event_id}
        filtered_finder = replay.filtered_neighbor_finder(dropped)

        # Efficient baseline suffix from the target's batch-boundary snapshot.
        replay.restore_memory(snapshots[target_boundary])
        replay.replay_range(
            target_boundary,
            target_event_id,
            neighbor_finder=replay.base_neighbor_finder,
        )
        original_backup = replay.backup_memory()
        original_materialized = replay.materialized_memory()
        original_logit = replay.logit(target, neighbor_finder=replay.base_neighbor_finder)

        # Re-run the longer no-op suffix from the deletion boundary. This gate
        # validates snapshot reuse and the exact local replay path used below.
        replay.restore_memory(snapshots[dropped_boundary])
        replay.replay_range(
            dropped_boundary,
            target_event_id,
            neighbor_finder=replay.base_neighbor_finder,
        )
        noop_backup = replay.backup_memory()
        noop_logit = replay.logit(target, neighbor_finder=replay.base_neighbor_finder)

        replay.restore_memory(original_backup)
        before_prediction = replay.backup_memory()
        frozen_logit = replay.logit(target, neighbor_finder=filtered_finder)
        prediction_mutation_error = memory_backup_max_error(
            before_prediction, replay.backup_memory()
        )
        frozen_materialized = replay.materialized_memory()

        replay.restore_memory(snapshots[dropped_boundary])
        replay.replay_range(
            dropped_boundary,
            target_event_id,
            neighbor_finder=filtered_finder,
            dropped_event_ids=dropped,
        )
        chronological_logit = replay.logit(target, neighbor_finder=filtered_finder)
        chronological_materialized = replay.materialized_memory()

        identity_gates = {
            "snapshot_suffix_logit_absolute_error": abs(noop_logit - original_logit),
            "snapshot_suffix_memory_max_error": memory_backup_max_error(
                original_backup, noop_backup
            ),
            "prediction_memory_mutation_max_error": prediction_mutation_error,
            "frozen_materialized_memory_max_error": float(
                torch.max(
                    torch.abs(frozen_materialized[0] - original_materialized[0])
                ).item()
            ),
        }
        failed = {key: value for key, value in identity_gates.items() if value > tolerance}
        if failed:
            raise RuntimeError(
                f"TGN replay identity gate failed for target {target_event_id}: {failed}"
            )
        case = {
            "selection": selection,
            "snapshot_boundaries": {
                "target": target_boundary,
                "dropped": dropped_boundary,
            },
            "identity_gates": identity_gates,
            "conditions": {
                "original_replay_logit": original_logit,
                "frozen_memory_deleted_neighborhood_logit": frozen_logit,
                "chronological_replay_deleted_logit": chronological_logit,
            },
            "contrasts": {
                "frozen_neighborhood_effect": frozen_logit - original_logit,
                "total_chronological_deletion_effect": chronological_logit
                - original_logit,
                "memory_replay_increment": chronological_logit - frozen_logit,
            },
            "classification": _classify(
                original_logit,
                frozen_logit,
                chronological_logit,
                classification_tolerance,
            ),
            "chronological_vs_original_materialized_state": _state_difference(
                original_materialized, chronological_materialized
            ),
        }
        cases.append(case)

    classifications: dict[str, int] = {}
    for case in cases:
        label = case["classification"]
        classifications[label] = classifications.get(label, 0) + 1
    increments = np.asarray(
        [case["contrasts"]["memory_replay_increment"] for case in cases]
    )
    frozen_effects = np.asarray(
        [case["contrasts"]["frozen_neighborhood_effect"] for case in cases]
    )
    total_effects = np.asarray(
        [case["contrasts"]["total_chronological_deletion_effect"] for case in cases]
    )
    result = {
        "status": "preregistered_tgn_batch_pilot",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path).resolve()),
        "seed": seed,
        "assets": {
            "checkpoint_sha256": replay.checkpoint_sha256,
            "selection_manifest_sha256": sha256_file(manifest_path),
        },
        "estimand": {
            "weights": "frozen final checkpoint parameters",
            "memory_initialization": "all-zero",
            "replay_batch_size": replay.batch_size,
            "batch_boundaries": "anchored to original event IDs",
        },
        "snapshot_cache": {
            "requested_boundary_count": len(boundaries),
            "materialized_boundary_count": len(snapshots),
        },
        "identity_tolerance": tolerance,
        "classification_tolerance": classification_tolerance,
        "selection_manifest": frozen_manifest,
        "summary": {
            "case_count": len(cases),
            "classifications": classifications,
            "median_frozen_neighborhood_effect": float(np.median(frozen_effects)),
            "median_total_chronological_deletion_effect": float(np.median(total_effects)),
            "median_memory_replay_increment": float(np.median(increments)),
            "median_absolute_memory_replay_increment": float(
                np.median(np.abs(increments))
            ),
            "maximum_identity_error": max(
                value for case in cases for value in case["identity_gates"].values()
            ),
        },
        "cases": cases,
    }
    discovery_count = int(config["pilot"].get("discovery_prefix_count", 0))
    if discovery_count:
        holdout = cases[discovery_count:]
        holdout_summary = _prospective_summary(holdout, seed + 100)
        compensation_fraction = holdout_summary["classifications"].get(
            "compensation", 0
        ) / len(holdout)
        amplification_fraction = holdout_summary["classifications"].get(
            "amplification", 0
        ) / len(holdout)
        holdout_summary["preregistered_decision"] = {
            "magnitude_and_prevalence_pass": (
                holdout_summary["material_increment_count_at_0_01"] >= 60
                and holdout_summary[
                    "median_absolute_increment_bootstrap_95_interval"
                ][0]
                > 0.05
            ),
            "heterogeneity_pass": (
                compensation_fraction >= 0.10 and amplification_fraction >= 0.10
            ),
        }
        result["prospective_split"] = {
            "discovery_rank_count": discovery_count,
            "holdout_rank_count": len(holdout),
            "holdout": holdout_summary,
        }
    destination = Path(output_path) if output_path else (
        repository_root
        / "explore_outputs/tgnn_mechanism_discovery/results/tgn_replay_batch20.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    return result
