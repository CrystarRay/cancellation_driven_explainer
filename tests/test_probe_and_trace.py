import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor/qiea"))

from TGNNmodels.xgraph.models.ext.tgat.graph import NeighborFinder
from sampling_cliff.probes import find_root_boundary_probe
from sampling_cliff.schemas import TargetEvent
from sampling_cliff.trace import trace_receptive_field


def chain_finder():
    adjacency = [[] for _ in range(20)]
    edges = [
        (1, 2, 1, 1.0),
        (1, 3, 2, 2.0),
        (1, 4, 3, 3.0),
        (1, 5, 4, 4.0),
        (4, 6, 5, 2.5),
        (10, 11, 6, 1.0),
    ]
    for source, destination, event_id, timestamp in edges:
        adjacency[source].append((destination, event_id, timestamp))
        adjacency[destination].append((source, event_id, timestamp))
    return NeighborFinder(adjacency, uniform=False)


def chain_events():
    return pd.DataFrame(
        [
            (1, 2, 1.0, 1),
            (1, 3, 2.0, 2),
            (1, 4, 3.0, 3),
            (1, 5, 4.0, 4),
            (4, 6, 2.5, 5),
            (10, 11, 1.0, 6),
        ],
        columns=["u", "i", "ts", "idx"],
    )


def test_probe_has_crossing_and_equal_pair_deltas():
    probe = find_root_boundary_probe(
        chain_finder(),
        TargetEvent(7, 1, 10, 8.0),
        k=3,
        events=chain_events(),
    )
    assert probe is not None
    assert probe.retimed_event_id == 1
    assert probe.displaced_event_id == 2
    outside_delta = probe.crossing_outside_time - probe.outside_control_time
    crossing_delta = probe.crossing_inside_time - probe.crossing_outside_time
    inside_delta = probe.inside_control_time - probe.crossing_inside_time
    assert outside_delta == crossing_delta == inside_delta


def test_probe_rejects_parallel_double_endpoint_crossing():
    events = pd.DataFrame(
        [(1, 2, 1.0, 1), (1, 2, 2.0, 2), (1, 3, 3.0, 3), (1, 4, 4.0, 4)],
        columns=["u", "i", "ts", "idx"],
    )
    adjacency = [[] for _ in range(12)]
    for source, destination, timestamp, event_id in events.itertuples(index=False, name=None):
        adjacency[source].append((destination, event_id, timestamp))
        adjacency[destination].append((source, event_id, timestamp))
    finder = NeighborFinder(adjacency, uniform=False)
    assert find_root_boundary_probe(
        finder, TargetEvent(5, 1, 10, 8.0), k=3, events=events
    ) is None


def test_two_hop_trace_contains_child_branch_without_padding():
    rows = trace_receptive_field(
        chain_finder(),
        TargetEvent(7, 1, 10, 8.0),
        num_layers=2,
        num_neighbors=3,
    )
    assert all(row.event_id != 0 for row in rows)
    assert any(row.depth == 2 and row.event_id == 5 and row.path[-2:] == (3, 5) for row in rows)
