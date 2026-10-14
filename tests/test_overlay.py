import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor/qiea"))

from TGNNmodels.xgraph.models.ext.tgat.graph import NeighborFinder
from sampling_cliff.overlay import RetimedNeighborFinder


def finder_with_star(times):
    adjacency = [[] for _ in range(len(times) + 2)]
    for event_id, timestamp in enumerate(times, start=1):
        other = event_id + 1
        adjacency[1].append((other, event_id, timestamp))
        adjacency[other].append((1, event_id, timestamp))
    return NeighborFinder(adjacency, uniform=False)


def sampled(finder, k=3, cutoff=99.0):
    return finder.get_temporal_neighbor([1], [cutoff], num_neighbors=k)[1][0].tolist()


def test_noop_overlay_is_byte_identical():
    base = finder_with_star([1.0, 2.0, 3.0, 4.0])
    overlay = RetimedNeighborFinder(base)
    for left, right in zip(
        base.get_temporal_neighbor([1], [5.0], num_neighbors=3),
        overlay.get_temporal_neighbor([1], [5.0], num_neighbors=3),
    ):
        assert np.array_equal(left, right)


def test_recent_k_and_strict_cutoff():
    base = finder_with_star([1.0, 2.0, 3.0, 4.0, 5.0])
    overlay = RetimedNeighborFinder(base)
    assert sampled(overlay) == [3, 4, 5]
    assert overlay.get_temporal_neighbor([1], [5.0], num_neighbors=4)[1][0].tolist() == [1, 2, 3, 4]


def test_boundary_crossing_and_controls():
    base = finder_with_star([1.0, 2.0, 3.0, 4.0])
    out_far = RetimedNeighborFinder(base, {1: 1.7})
    out_near = RetimedNeighborFinder(base, {1: 1.9})
    in_near = RetimedNeighborFinder(base, {1: 2.1})
    in_far = RetimedNeighborFinder(base, {1: 2.3})
    assert sampled(out_far) == sampled(out_near) == [2, 3, 4]
    assert sampled(in_near) == sampled(in_far) == [1, 3, 4]


def test_deletion_occurs_before_truncation_and_backfills():
    base = finder_with_star([1.0, 2.0, 3.0, 4.0, 5.0])
    overlay = RetimedNeighborFinder(base, removed_event_ids={5})
    assert sampled(overlay) == [2, 3, 4]


def test_fixed_window_mask_does_not_backfill():
    base = finder_with_star([1.0, 2.0, 3.0, 4.0, 5.0])
    overlay = RetimedNeighborFinder(base, masked_event_ids={5})
    assert sampled(overlay) == [3, 4, 0]


def test_stable_event_id_tie_break_and_retime_after_cutoff():
    base = finder_with_star([1.0, 2.0, 2.0, 4.0])
    overlay = RetimedNeighborFinder(base, {1: 5.0})
    assert sampled(overlay, cutoff=5.0) == [2, 3, 4]
    assert sampled(overlay, cutoff=5.1) == [3, 4, 1]
