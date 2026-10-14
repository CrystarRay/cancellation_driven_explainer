import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling_cliff.matched_k import (
    dependency_excess,
    matched_selection_key,
    summarize_matched_cases,
    union_event_panel,
)


def test_matched_selection_key_is_k_independent_and_tuple_sensitive():
    key = matched_selection_key(7, "wiki", 100, "source")
    assert key == matched_selection_key(7, "wiki", 100, "source")
    assert key != matched_selection_key(7, "wiki", 100, "destination")
    assert key != matched_selection_key(7, "wiki", 101, "source")


def test_union_panel_is_stable_deduplicated_k_order():
    assert union_event_panel({20: [4, 5], 5: [1, 2, 3], 10: [3, 4]}) == [1, 2, 3, 4, 5]


def test_dependency_excess_uses_maximum_control():
    comparisons = {
        "outside_control": {"normalized_l1": 0.2},
        "crossing": {"normalized_l1": 0.7},
        "inside_control": {"normalized_l1": 0.1},
    }
    assert abs(dependency_excess(comparisons) - 0.5) < 1e-12


def test_summary_reports_paired_deltas_and_gate_patterns():
    cases = [
        {
            "per_k": {
                "5": {"dependency_excess": 0.2, "case_gate_passed": True},
                "10": {"dependency_excess": 0.15, "case_gate_passed": True},
                "20": {"dependency_excess": 0.05, "case_gate_passed": False},
            }
        }
    ]
    result = summarize_matched_cases(cases, (5, 10, 20), 1)
    assert abs(
        result["paired_dependency_excess_deltas"]["k10_minus_k5"]["median"] + 0.05
    ) < 1e-12
    assert result["gate_pattern_counts"] == {"pass->pass->fail": 1}
