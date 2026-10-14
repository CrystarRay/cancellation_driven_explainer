import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling_cliff.summarize import summarize_cases, wilson_interval


def _case(crossing_logit, control_logit, occurrence_diff, crossing_l1=None, control_l1=0.0):
    profile = None
    if crossing_l1 is not None:
        profile = {
            "comparisons": {
                "outside_control": {"normalized_l1": control_l1, "rbo_switch": 0.0},
                "crossing": {"normalized_l1": crossing_l1, "rbo_switch": 0.8},
                "inside_control": {"normalized_l1": control_l1, "rbo_switch": 0.0},
            },
            "effects": {
                "crossing_outside": {"1": 0.2},
                "crossing_inside": {"1": 0.3},
            },
        }
    return {
        "conditions": {
            "crossing_outside": {"logit": 1.0},
            "crossing_inside": {"logit": 1.0 + crossing_logit},
        },
        "comparisons": {
            "outside_control": {"absolute_logit_change": control_logit},
            "crossing": {
                "absolute_logit_change": crossing_logit,
                "occurrence_symmetric_difference": occurrence_diff,
            },
            "inside_control": {"absolute_logit_change": control_logit},
        },
        "dependency_profile": profile,
    }


def test_summary_uses_controls_and_only_profiled_denominator():
    result = summarize_cases(
        [
            _case(0.05, 0.01, 8, crossing_l1=0.3, control_l1=0.05),
            _case(0.30, 0.05, 4, crossing_l1=None),
        ]
    )
    assert result["all_valid_cases"]["prediction_stable"]["successes"] == 1
    assert result["all_valid_cases"]["prediction_jump_excess"]["successes"] == 1
    profile = result["uniform_profile_sample"]
    assert profile["dependency_switch"]["total"] == 1
    assert profile["prediction_dependency_decoupling_candidate"]["successes"] == 1


def test_wilson_interval_contains_observed_proportion():
    lower, upper = wilson_interval(5, 10)
    assert lower < 0.5 < upper
