from __future__ import annotations

from collections import Counter

import numpy as np

from .overlay import RetimedNeighborFinder


def select_profile_events(traces, maximum: int, required_event_ids=()) -> list[int]:
    counts = Counter(row.event_id for trace in traces for row in trace)
    required = list(dict.fromkeys(int(value) for value in required_event_ids))
    if len(required) > maximum:
        raise ValueError("Required events exceed the profile panel size")
    ranked = [
        event_id
        for event_id, _ in sorted(counts.items(), key=lambda row: (-row[1], row[0]))
        if event_id not in required
    ]
    return required + ranked[: maximum - len(required)]


def deletion_profile(
    model,
    target,
    base_finder,
    shifted_timestamps,
    event_ids,
    *,
    backfill: bool = True,
):
    condition_finder = RetimedNeighborFinder(base_finder, shifted_timestamps)
    baseline = model.logit(target, neighbor_finder=condition_finder)
    effects: dict[int, float] = {}
    for event_id in event_ids:
        deletion_finder = RetimedNeighborFinder(
            base_finder,
            shifted_timestamps,
            removed_event_ids={event_id} if backfill else None,
            masked_event_ids=None if backfill else {event_id},
        )
        deleted = model.logit(target, neighbor_finder=deletion_finder)
        effects[int(event_id)] = float(baseline - deleted)
    return baseline, effects


def rank_biased_overlap(left_ranking, right_ranking, p: float = 0.9, depth: int = 10):
    depth = min(depth, len(left_ranking), len(right_ranking))
    if depth == 0:
        return 1.0
    weighted = 0.0
    left_seen, right_seen = set(), set()
    overlap = 0.0
    for index in range(depth):
        left_seen.add(left_ranking[index])
        right_seen.add(right_ranking[index])
        overlap = len(left_seen & right_seen) / (index + 1)
        weighted += (1.0 - p) * overlap * (p**index)
    return float(weighted + overlap * (p**depth))


def compare_profiles(left: dict[int, float], right: dict[int, float], top_k: int = 5):
    event_ids = sorted(set(left) | set(right))
    a = np.asarray([left.get(event_id, 0.0) for event_id in event_ids], dtype=np.float64)
    b = np.asarray([right.get(event_id, 0.0) for event_id in event_ids], dtype=np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    cosine_distance = 0.0 if denom == 0 and np.array_equal(a, b) else (
        1.0 if denom == 0 else 1.0 - float(np.dot(a, b) / denom)
    )
    normalized_l1 = float(np.abs(a - b).sum() / max(np.abs(a).sum() + np.abs(b).sum(), 1e-12))
    count = min(top_k, len(event_ids))
    top_a = {event_ids[index] for index in np.argsort(-np.abs(a), kind="stable")[:count]}
    top_b = {event_ids[index] for index in np.argsort(-np.abs(b), kind="stable")[:count]}
    union = top_a | top_b
    left_ranking = sorted(event_ids, key=lambda event_id: (-abs(left.get(event_id, 0.0)), event_id))
    right_ranking = sorted(event_ids, key=lambda event_id: (-abs(right.get(event_id, 0.0)), event_id))
    rbo = rank_biased_overlap(left_ranking, right_ranking, p=0.9, depth=10)
    return {
        "cosine_distance": cosine_distance,
        "normalized_l1": normalized_l1,
        "top_k": count,
        "top_k_jaccard": 1.0 if not union else len(top_a & top_b) / len(union),
        "rbo_at_10_p_0_9": rbo,
        "rbo_switch": 1.0 - rbo,
    }
