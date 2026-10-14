from __future__ import annotations

import numpy as np

from .overlay import RetimedNeighborFinder
from .schemas import BoundaryProbe, TargetEvent


def _sampled_ids(finder, node: int, cutoff: float, k: int) -> tuple[int, ...]:
    _, events, _ = finder.get_temporal_neighbor([node], [cutoff], num_neighbors=k)
    return tuple(int(value) for value in events[0] if int(value) != 0)


def find_root_boundary_probe(
    base_finder,
    target: TargetEvent,
    k: int,
    events=None,
    root_sides: tuple[str, ...] = ("source", "destination"),
    rejection_counts: dict[str, int] | None = None,
) -> BoundaryProbe | None:
    def reject(reason: str) -> None:
        if rejection_counts is not None:
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    nodes_by_side = {"source": target.source, "destination": target.destination}
    for root_side in root_sides:
        if root_side not in nodes_by_side:
            raise ValueError(f"Unknown root side: {root_side}")
        node = nodes_by_side[root_side]
        _, event_ids, times = base_finder.find_before(node, target.timestamp)
        if len(event_ids) <= k:
            reject("insufficient_history")
            continue
        boundary_index = len(event_ids) - k
        candidate_index = boundary_index - 1
        if candidate_index < 0:
            reject("missing_outside_candidate")
            continue
        boundary = np.float32(times[boundary_index])
        # Avoid ambiguous probes at an existing timestamp tie.
        if np.float32(times[candidate_index]) == boundary:
            reject("candidate_boundary_timestamp_tie")
            continue
        if (
            boundary_index + 1 < len(times)
            and np.float32(times[boundary_index + 1]) == boundary
        ):
            reject("boundary_inside_timestamp_tie")
            continue
        lower_spacing = float(boundary - np.nextafter(boundary, np.float32(-np.inf), dtype=np.float32))
        upper_spacing = float(np.nextafter(boundary, np.float32(np.inf), dtype=np.float32) - boundary)
        # Use a shared representable h so all three pair contrasts have the
        # same magnitude: b-3h -> b-h, b-h -> b+h, b+h -> b+3h.
        h = np.float32(4.0 * max(lower_spacing, upper_spacing))
        t_minus = np.float32(boundary - h)
        t_minus3 = np.float32(boundary - np.float32(3.0) * h)
        t_plus = np.float32(boundary + h)
        t_plus3 = np.float32(boundary + np.float32(3.0) * h)
        if not (t_plus3 < np.float32(target.timestamp)):
            reject("control_time_reaches_target")
            continue
        retimed = int(event_ids[candidate_index])
        displaced = int(event_ids[boundary_index])
        variants = {
            "outside_control": float(t_minus3),
            "outside": float(t_minus),
            "inside": float(t_plus),
            "inside_control": float(t_plus3),
        }
        samples = {
            name: _sampled_ids(RetimedNeighborFinder(base_finder, {retimed: ts}), node, target.timestamp, k)
            for name, ts in variants.items()
        }
        if samples["outside_control"] != samples["outside"]:
            reject("outside_control_membership_changed")
            continue
        if samples["inside"] != samples["inside_control"]:
            reject("inside_control_membership_changed")
            continue
        other_node = target.destination if root_side == "source" else target.source
        other_outside = _sampled_ids(
            RetimedNeighborFinder(base_finder, {retimed: float(t_minus)}),
            other_node,
            target.timestamp,
            k,
        )
        other_inside = _sampled_ids(
            RetimedNeighborFinder(base_finder, {retimed: float(t_plus)}),
            other_node,
            target.timestamp,
            k,
        )
        if other_outside != other_inside:
            reject("opposite_target_root_changed")
            continue
        if events is not None:
            candidate_row = events.iloc[retimed - 1]
            displaced_row = events.iloc[displaced - 1]
            candidate_endpoints = {int(candidate_row["u"]), int(candidate_row["i"])}
            displaced_endpoints = {int(displaced_row["u"]), int(displaced_row["i"])}
            # Parallel candidate/displaced edges would cross the same boundary
            # at both endpoints and are not a single-local-boundary treatment.
            if candidate_endpoints == displaced_endpoints:
                reject("parallel_candidate_displaced_endpoints")
                continue
            other_endpoints = [value for value in candidate_endpoints if value != int(node)]
            if len(other_endpoints) != 1:
                reject("candidate_endpoint_contract_failed")
                continue
            candidate_other = other_endpoints[0]
            start = int(base_finder.off_set_l[candidate_other])
            stop = int(base_finder.off_set_l[candidate_other + 1])
            other_times = np.asarray(base_finder.node_ts_l[start:stop], dtype=np.float64)
            other_event_ids = np.asarray(base_finder.edge_idx_l[start:stop], dtype=np.int64)
            incident = (
                (other_times >= float(t_minus3))
                & (other_times <= float(t_plus3))
                & (other_event_ids != retimed)
            )
            if bool(np.any(incident)):
                reject("candidate_other_endpoint_collision")
                continue
        outside, inside = set(samples["outside"]), set(samples["inside"])
        if inside - outside != {retimed} or outside - inside != {displaced}:
            reject("crossing_not_exact_one_for_one")
            continue
        return BoundaryProbe(
            target=target,
            context_node=int(node),
            context_cutoff=float(target.timestamp),
            root_side=root_side,
            retimed_event_id=retimed,
            displaced_event_id=displaced,
            boundary_time=float(boundary),
            crossing_outside_time=float(t_minus),
            crossing_inside_time=float(t_plus),
            outside_control_time=float(t_minus3),
            inside_control_time=float(t_plus3),
        )
    return None
