import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling_cliff.dependency import rank_biased_overlap, select_profile_events


def test_profile_panel_always_contains_boundary_events():
    traces = [
        [SimpleNamespace(event_id=1), SimpleNamespace(event_id=1), SimpleNamespace(event_id=2)]
    ]
    selected = select_profile_events(traces, 3, required_event_ids=(8, 9))
    assert selected == [8, 9, 1]


def test_rbo_identical_and_disjoint_rankings():
    assert rank_biased_overlap([1, 2, 3], [1, 2, 3]) == 1.0
    assert rank_biased_overlap([1, 2, 3], [4, 5, 6]) == 0.0

