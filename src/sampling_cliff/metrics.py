from __future__ import annotations

from collections import Counter

from .trace import occurrence_keys, unique_event_ids


def compare_traces(left, right) -> dict[str, float | int]:
    left_events, right_events = unique_event_ids(left), unique_event_ids(right)
    union = left_events | right_events
    left_keys, right_keys = occurrence_keys(left), occurrence_keys(right)
    left_counts = Counter(row.event_id for row in left)
    right_counts = Counter(row.event_id for row in right)
    multiplicity_l1 = sum(
        abs(left_counts[event_id] - right_counts[event_id]) for event_id in union
    )
    return {
        "left_occurrences": len(left),
        "right_occurrences": len(right),
        "occurrence_symmetric_difference": len(left_keys ^ right_keys),
        "unique_event_symmetric_difference": len(left_events ^ right_events),
        "unique_event_jaccard": 1.0 if not union else len(left_events & right_events) / len(union),
        "multiplicity_l1": int(multiplicity_l1),
    }

