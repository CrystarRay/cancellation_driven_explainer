from __future__ import annotations

from collections.abc import Mapping, Set

import numpy as np


class RetimedNeighborFinder:
    """A read-only intervention layer over the frozen TGAT history.

    The implementation deliberately matches QIEA TGAT: strict ``time < cutoff``,
    stable chronological ordering, recent-K selection, and left-aligned padding.
    Removed events are filtered *before* recent-K selection so deletion can
    backfill from the real history.
    """

    def __init__(
        self,
        base,
        shifted_timestamps: Mapping[int, float] | None = None,
        removed_event_ids: Set[int] | None = None,
        masked_event_ids: Set[int] | None = None,
    ) -> None:
        self.base = base
        self.uniform = bool(base.uniform)
        self.shifted_timestamps = {
            int(event_id): float(timestamp)
            for event_id, timestamp in (shifted_timestamps or {}).items()
        }
        self.removed_event_ids = {int(value) for value in (removed_event_ids or set())}
        self.masked_event_ids = {int(value) for value in (masked_event_ids or set())}
        self._affected_event_ids = np.asarray(
            sorted(set(self.shifted_timestamps) | self.removed_event_ids), dtype=np.int64
        )

    def find_before(self, src_idx: int, cut_time: float):
        start = int(self.base.off_set_l[int(src_idx)])
        stop = int(self.base.off_set_l[int(src_idx) + 1])
        event_ids = np.asarray(self.base.edge_idx_l[start:stop])
        if self._affected_event_ids.size == 0 or not np.any(
            np.isin(event_ids, self._affected_event_ids)
        ):
            return self.base.find_before(src_idx, cut_time)
        nodes = np.asarray(self.base.node_idx_l[start:stop])
        times = np.asarray(self.base.node_ts_l[start:stop], dtype=np.float64).copy()

        if self.shifted_timestamps and event_ids.size:
            for event_id, shifted_time in self.shifted_timestamps.items():
                times[event_ids == event_id] = shifted_time
        if event_ids.size:
            # Native adjacency insertion order is event-ID order.  Explicitly
            # use it as the stable tie-break so behavior remains auditable.
            order = np.lexsort((event_ids, times))
            nodes, event_ids, times = nodes[order], event_ids[order], times[order]

        visible = times < float(cut_time)
        if self.removed_event_ids:
            visible &= ~np.isin(event_ids, np.fromiter(self.removed_event_ids, dtype=np.int64))
        return nodes[visible], event_ids[visible], times[visible]

    def get_temporal_neighbor(
        self,
        src_idx_l,
        cut_time_l,
        num_neighbors: int = 20,
        edge_idx_preserve_list=None,
    ):
        if self.uniform:
            raise NotImplementedError("Sampling Cliff requires deterministic recent-K sampling")
        sources = np.asarray(src_idx_l)
        cutoffs = np.asarray(cut_time_l)
        if len(sources) != len(cutoffs):
            raise ValueError("sources and cutoffs must have equal length")
        out_nodes = np.zeros((len(sources), num_neighbors), dtype=np.int32)
        out_events = np.zeros((len(sources), num_neighbors), dtype=np.int32)
        out_times = np.zeros((len(sources), num_neighbors), dtype=np.float32)
        preserve = None if edge_idx_preserve_list is None else np.asarray(edge_idx_preserve_list)
        for row, (source, cutoff) in enumerate(zip(sources, cutoffs)):
            nodes, events, times = self.find_before(int(source), float(cutoff))
            nodes, events, times = (
                nodes[-num_neighbors:], events[-num_neighbors:], times[-num_neighbors:]
            )
            if self.masked_event_ids:
                mask = ~np.isin(
                    events, np.fromiter(self.masked_event_ids, dtype=np.int64)
                )
                nodes, events, times = nodes[mask], events[mask], times[mask]
            # Kept for exact compatibility with the vendored model API.  New
            # causal deletion experiments should use removed_event_ids above.
            if preserve is not None:
                mask = np.isin(events, preserve)
                nodes, events, times = nodes[mask], events[mask], times[mask]
            size = len(nodes)
            out_nodes[row, :size] = nodes
            out_events[row, :size] = events
            out_times[row, :size] = times
        return out_nodes, out_events, out_times
