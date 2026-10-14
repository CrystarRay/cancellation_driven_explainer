import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor/qiea"))

from TGNNmodels.xgraph.models.ext.tgat.graph import NeighborFinder
from sampling_cliff.schemas import TargetEvent
from sampling_cliff.tgn_boundary import AuditedFinder, _trace_records, readout
from sampling_cliff.trace import trace_receptive_field


def _finder():
    adjacency = [[] for _ in range(12)]
    for source, destination, event, timestamp in (
        (1, 2, 1, 1.0), (1, 3, 2, 2.0), (1, 4, 3, 3.0),
        (4, 5, 4, 2.5), (10, 11, 5, 1.0),
    ):
        adjacency[source].append((destination, event, timestamp))
        adjacency[destination].append((source, event, timestamp))
    return NeighborFinder(adjacency, uniform=False)


def test_tgn_trace_matches_batched_neighbor_recursion_without_source_branch():
    base = _finder()
    actual = AuditedFinder(base)
    nodes, _, times = actual.get_temporal_neighbor([1, 10, 0], [8.0] * 3, 2)
    actual.get_temporal_neighbor(nodes.flatten(), times.flatten(), 2)
    target = TargetEvent(6, 1, 10, 8.0)
    tgn = trace_receptive_field(base, target, num_layers=2, num_neighbors=2,
                                recurse_source=False)
    tgat = trace_receptive_field(base, target, num_layers=2, num_neighbors=2)
    assert actual.records == _trace_records(tgn)
    assert actual.records != _trace_records(tgat)
    assert any(row.event_id == 4 and row.path == (3, 4) for row in tgn)
    assert all(not (row.depth == 2 and len(row.path) == 1) for row in tgn)


def test_audited_mask_preserves_recent_window_and_never_backfills():
    finder = AuditedFinder(_finder(), masked_event_ids={3})
    nodes, events, _ = finder.get_temporal_neighbor([1], [8.0], 2)
    assert events.tolist() == [[2, 0]]
    assert nodes.tolist() == [[3, 0]]
    assert finder.checked_mask_contexts == 1
    assert 1 not in events


def test_nonboundary_readout_removes_boundary_only_signal():
    effects = {
        "outside_control": {1: 10.0, 2: 1.0},
        "crossing_outside": {1: 10.0, 2: 1.0},
        "crossing_inside": {1: -10.0, 2: 1.0},
        "inside_control": {1: -10.0, 2: 1.0},
    }
    assert readout(effects, {1, 2})["dependency_excess"] > 0.9
    retained = readout(effects, {2})
    assert retained["dependency_excess"] == 0.0
    assert retained["raw_l1_excess"] == 0.0
    assert retained["profile_l1_norms"]["crossing_outside"] == 1.0
    empty = readout(effects, set())
    assert empty["event_count"] == 0
    assert empty["dependency_excess"] == 0.0
