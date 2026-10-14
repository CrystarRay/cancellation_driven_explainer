import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling_cliff.closure_analysis import DEFAULT_FILENAMES, build_closure_summary


def test_missing_artifacts_are_reported_without_crashing():
    with tempfile.TemporaryDirectory() as directory:
        summary = build_closure_summary(Path(directory))
    assert len(summary["missing_artifacts"]) == len(DEFAULT_FILENAMES)
    assert summary["base_gates"]["wikipedia"]["status"] == "missing"
    assert summary["controlled_factorial_and_binding"]["wikipedia"]["status"] == "missing"


def test_strict_equifinality_and_subtree_gate():
    base = {
        "valid_case_count": 2,
        "identity_gate": {"trace_exact_match": True, "logit_absolute_error": 0.0},
        "summary": {"primary_continuation_gate": {"passed": True}},
        "cases": [
            {
                "probe": {"target": {"event_id": 7}, "root_side": "source"},
                "conditions": {
                    "crossing_outside": {"logit": 1.0},
                    "crossing_inside": {"logit": 1.1},
                },
                "comparisons": {"crossing": {"absolute_logit_change": 0.1}},
                "dependency_profile": {
                    "comparisons": {
                        "crossing": {"normalized_l1": 0.2},
                        "outside_control": {"normalized_l1": 0.05},
                        "inside_control": {"normalized_l1": 0.05},
                    },
                    "effects": {
                        "crossing_outside": {"1": 0.2},
                        "crossing_inside": {"1": 0.3},
                    },
                },
            },
            {
                "probe": {"target": {"event_id": 8}, "root_side": "destination"},
                "conditions": {
                    "crossing_outside": {"logit": 1.0},
                    "crossing_inside": {"logit": -1.0},
                },
                "comparisons": {"crossing": {"absolute_logit_change": 0.05}},
                "dependency_profile": {
                    "comparisons": {
                        "crossing": {"normalized_l1": 0.4},
                        "outside_control": {"normalized_l1": 0.0},
                        "inside_control": {"normalized_l1": 0.0},
                    },
                    "effects": {
                        "crossing_outside": {"1": 0.2},
                        "crossing_inside": {"1": 0.3},
                    },
                },
            },
        ],
    }
    subtree = {
        "all_identity_gates_passed": True,
        "summary": {
            "full_subtree_inputs": {
                "case_count": 2,
                "positive_reduction_count": 2,
                "dependency_distance_absolute_reduction": {
                    "median_bootstrap_95_interval": [0.01, 0.04]
                },
            }
        },
    }
    with tempfile.TemporaryDirectory() as directory:
        results_dir = Path(directory)
        (results_dir / "wikipedia_batch100.json").write_text(json.dumps(base))
        (results_dir / "wikipedia_subtree100.json").write_text(json.dumps(subtree))
        result = build_closure_summary(results_dir)["base_gates"]["wikipedia"]
        assert result["passed"] is True
        equifinality = result["natural_equifinality"]
        assert equifinality["control_adjusted_robustness"]["prevalence"]["successes"] == 1
        assert equifinality["control_adjusted_robustness"]["cases"][0]["target_event_id"] == 7
        assert equifinality["protocol_two_condition"]["prevalence"]["successes"] == 2


def test_joint_path_reports_quadrants_and_frozen_failure_rescue():
    cases = []
    for event_id in range(12):
        cases.append(
            {
                "target_event_id": event_id,
                "absolute_prediction_change": 0.2,
                "patches": {
                    "neighbor_subtree_representation": {
                        "outside_logit_absolute_error": 0.3,
                        "dependency_distance_absolute_reduction": -0.1,
                    },
                    "candidate_content_time_and_root_query": {
                        "outside_logit_absolute_error": 0.1,
                        "dependency_distance_absolute_reduction": 0.1 if event_id < 6 else -0.1,
                    },
                },
            }
        )
    payload = {
        "case_count": 12,
        "all_identity_gates_passed": True,
        "patch_names": [
            "neighbor_subtree_representation",
            "candidate_content_time_and_root_query",
        ],
        "cases": cases,
    }
    with tempfile.TemporaryDirectory() as directory:
        results_dir = Path(directory)
        (results_dir / "wikipedia_joint_patch100.json").write_text(json.dumps(payload))
        result = build_closure_summary(results_dir)["joint_path"]["wikipedia"]
        assert result["frozen_candidate_subtree_failures"]["joint_path_rescued_count"] == 6
        assert result["frozen_candidate_subtree_failures"]["descriptive_gate_at_least_6_of_12"] is True
        assert result["restoration_quadrants"]["candidate_content_time_and_root_query"] == {
            "both": 6,
            "prediction_only": 6,
            "dependency_only": 0,
            "neither": 0,
        }
