from __future__ import annotations

import hashlib

from .data import target_from_id
from .probes import find_root_boundary_probe


def _selection_key(seed: int, dataset: str, target_id: int, root_side: str) -> str:
    value = f"{seed}:{dataset}:{target_id}:{root_side}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def select_boundary_probes(
    events,
    base_finder,
    *,
    dataset: str,
    seed: int,
    test_start_ratio: float,
    target_count: int,
    k: int,
):
    start_id = max(1, int(len(events) * test_start_ratio) + 1)
    candidates = []
    rejection_counts: dict[str, int] = {}
    targets_with_valid_probe = 0
    valid_side_count = 0
    for target_id in range(start_id, len(events) + 1):
        target = target_from_id(events, target_id)
        side_probes = []
        for side in ("source", "destination"):
            probe = find_root_boundary_probe(
                base_finder,
                target,
                k,
                events=events,
                root_sides=(side,),
                rejection_counts=rejection_counts,
            )
            if probe is not None:
                key = _selection_key(seed, dataset, target_id, side)
                side_probes.append((key, probe))
                valid_side_count += 1
        if not side_probes:
            continue
        targets_with_valid_probe += 1
        candidates.append(min(side_probes, key=lambda row: row[0]))

    # The estimand is context-node-diverse admissible positive-event queries.
    # Hash priority, not outcome, decides which target represents a context.
    by_context = {}
    for key, probe in candidates:
        current = by_context.get(probe.context_node)
        if current is None or key < current[0]:
            by_context[probe.context_node] = (key, probe)
    ranked = sorted(by_context.values(), key=lambda row: row[0])
    selected = [probe for _, probe in ranked[:target_count]]
    manifest = {
        "method": "sha256-priority-one-side-per-target-one-case-per-context-node",
        "seed": seed,
        "test_start_event_id": start_id,
        "screened_target_count": len(events) - start_id + 1,
        "targets_with_valid_probe": targets_with_valid_probe,
        "valid_side_count": valid_side_count,
        "rejection_counts_by_side_attempt": rejection_counts,
        "distinct_valid_context_count": len(ranked),
        "selected_count": len(selected),
        "selected": [
            {
                "selection_sha256": key,
                "target_event_id": probe.target.event_id,
                "root_side": probe.root_side,
                "context_node": probe.context_node,
                "retimed_event_id": probe.retimed_event_id,
                "displaced_event_id": probe.displaced_event_id,
            }
            for key, probe in ranked[:target_count]
        ],
    }
    return selected, manifest
