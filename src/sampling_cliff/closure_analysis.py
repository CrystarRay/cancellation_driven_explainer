from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .summarize import distribution_record, proportion_record


DEFAULT_FILENAMES = {
    "wikipedia_base": "wikipedia_batch100.json",
    "reddit_base": "reddit_batch100.json",
    "wikipedia_subtree": "wikipedia_subtree100.json",
    "reddit_subtree": "reddit_subtree100.json",
    "wikipedia_joint_path": "wikipedia_joint_patch100.json",
    "reddit_joint_path": "reddit_joint_patch100.json",
    "wikipedia_controlled": "wikipedia_controlled_subtree100.json",
    "reddit_controlled": "reddit_controlled_subtree100.json",
    "wikipedia_full_panel": "wikipedia_full_panel100.json",
    "reddit_full_panel": "reddit_full_panel100.json",
    "wikipedia_fixed_window": "wikipedia_full_panel100_fixed_window.json",
    "reddit_fixed_window": "reddit_full_panel100_fixed_window.json",
    "wikipedia_full_panel_subtree": "wikipedia_full_panel_subtree20.json",
    "reddit_full_panel_subtree": "reddit_full_panel_subtree20.json",
    "k5_base": "wikipedia_k5_100.json",
    "k5_fixed_window": "wikipedia_k5_100_fixed_window.json",
    "k20_base": "wikipedia_k20_100.json",
    "k20_fixed_window": "wikipedia_k20_100_fixed_window.json",
    "matched_k": "wikipedia_matched_k100.json",
    "tgn_batch20": "tgn_replay_batch20.json",
    "tgn_batch100": "tgn_replay_batch100.json",
}


def _load(results_dir: Path, key: str) -> dict[str, Any]:
    path = results_dir / DEFAULT_FILENAMES[key]
    if not path.exists():
        return {"availability": "missing", "path": str(path)}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return {"availability": "invalid", "path": str(path), "error": str(error)}
    return {"availability": "available", "path": str(path), "data": data}


def _public(loaded: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in loaded.items() if key != "data"}


def _equifinality(base: dict[str, Any]) -> dict[str, Any]:
    strict_rows = []
    sensitivity_rows = []
    for case in base.get("cases", []):
        profile = case.get("dependency_profile")
        if not profile:
            continue
        logit_change = case["comparisons"]["crossing"]["absolute_logit_change"]
        comparisons = profile["comparisons"]
        dependency_distance = comparisons["crossing"]["normalized_l1"]
        dependency_excess = dependency_distance - max(
            comparisons["outside_control"]["normalized_l1"],
            comparisons["inside_control"]["normalized_l1"],
        )
        conditions = case["conditions"]
        same_sign = conditions["crossing_outside"]["logit"] * conditions["crossing_inside"]["logit"] >= 0.0
        effects = profile["effects"]
        outside_norm = sum(abs(value) for value in effects["crossing_outside"].values())
        inside_norm = sum(abs(value) for value in effects["crossing_inside"].values())
        probe = case.get("probe", {})
        row = {
            "target_event_id": probe.get("target", {}).get("event_id"),
            "root_side": probe.get("root_side"),
            "absolute_logit_change": logit_change,
            "crossing_normalized_l1": dependency_distance,
            "dependency_excess_over_max_control": dependency_excess,
            "crossing_outside_profile_l1_norm": outside_norm,
            "crossing_inside_profile_l1_norm": inside_norm,
            "same_logit_sign": same_sign,
        }
        if logit_change <= 0.1 and dependency_distance >= 0.1:
            sensitivity_rows.append(row)
        if (
            logit_change <= 0.1
            and same_sign
            and outside_norm >= 1e-3
            and inside_norm >= 1e-3
            and dependency_excess >= 0.1
        ):
            strict_rows.append(row)
    profiled = sum(case.get("dependency_profile") is not None for case in base.get("cases", []))
    return {
        "control_adjusted_robustness": {
            "definition": {
                "absolute_logit_change_lte": 0.1,
                "same_logit_sign": True,
                "minimum_each_profile_l1_norm": 1e-3,
                "dependency_normalized_l1_excess_over_max_control_gte": 0.1,
            },
            "prevalence": proportion_record(len(strict_rows), profiled),
            "cases": strict_rows,
        },
        "protocol_two_condition": {
            "definition": {
                "absolute_logit_change_lte": 0.1,
                "crossing_normalized_l1_gte": 0.1,
                "uses_control_excess": False,
            },
            "prevalence": proportion_record(len(sensitivity_rows), profiled),
            "cases": sensitivity_rows,
        },
    }


def _mediation_gate(subtree: dict[str, Any]) -> dict[str, Any]:
    record = subtree.get("summary", {}).get("full_subtree_inputs", {})
    distribution = record.get("dependency_distance_absolute_reduction", {})
    total = record.get("case_count", 0)
    positive = record.get("positive_reduction_count", 0)
    interval = distribution.get("median_bootstrap_95_interval", [])
    passed = bool(
        len(interval) == 2
        and interval[0] > 0.0
        and total
        and positive / total >= 0.60
        and subtree.get("all_identity_gates_passed") is True
    )
    return {
        "criteria": {
            "median_bootstrap_95_lower_gt_zero": True,
            "positive_proportion_gte": 0.60,
            "all_identity_gates_passed": True,
        },
        "distribution": distribution,
        "positive_reduction": proportion_record(positive, total),
        "identity_gates_passed": subtree.get("all_identity_gates_passed"),
        "passed": passed,
    }


def _dataset_gate(base_loaded: dict[str, Any], subtree_loaded: dict[str, Any]) -> dict[str, Any]:
    if base_loaded["availability"] != "available" or subtree_loaded["availability"] != "available":
        return {
            "status": "missing",
            "base": _public(base_loaded),
            "subtree": _public(subtree_loaded),
        }
    base = base_loaded["data"]
    subtree = subtree_loaded["data"]
    base_identity = base.get("identity_gate", {})
    base_identity_passed = bool(
        base_identity.get("trace_exact_match") is True
        and base_identity.get("logit_absolute_error") == 0.0
    )
    mediation = _mediation_gate(subtree)
    return {
        "status": "complete",
        "base_case_count": base.get("valid_case_count", len(base.get("cases", []))),
        "base_identity_gate_passed": base_identity_passed,
        "sampling_gate": base.get("summary", {}).get("primary_continuation_gate"),
        "subtree_mediation_gate": mediation,
        "natural_equifinality": _equifinality(base),
        "passed": base_identity_passed and mediation["passed"],
        "sources": [_public(base_loaded), _public(subtree_loaded)],
    }


def _joint_path(loaded: dict[str, Any]) -> dict[str, Any]:
    if loaded["availability"] != "available":
        return {"status": "missing", "source": _public(loaded)}
    data = loaded["data"]
    patch_names = data.get("patch_names") or sorted(data.get("summary", {}))
    quadrants: dict[str, dict[str, int]] = {}
    associations: dict[str, dict[str, Any]] = {}
    for patch_name in patch_names:
        counts = {"both": 0, "prediction_only": 0, "dependency_only": 0, "neither": 0}
        prediction_reductions = []
        dependency_reductions = []
        for case in data.get("cases", []):
            patch = case.get("patches", {}).get(patch_name)
            if patch is None:
                continue
            prediction_positive = (
                case.get("absolute_prediction_change", 0.0)
                - patch.get("outside_logit_absolute_error", float("inf"))
                > 0.0
            )
            dependency_positive = patch.get("dependency_distance_absolute_reduction", 0.0) > 0.0
            prediction_reductions.append(
                case.get("absolute_prediction_change", 0.0)
                - patch.get("outside_logit_absolute_error", float("nan"))
            )
            dependency_reductions.append(
                patch.get("dependency_distance_absolute_reduction", float("nan"))
            )
            if prediction_positive and dependency_positive:
                counts["both"] += 1
            elif prediction_positive:
                counts["prediction_only"] += 1
            elif dependency_positive:
                counts["dependency_only"] += 1
            else:
                counts["neither"] += 1
        quadrants[patch_name] = counts
        frame = pd.DataFrame(
            {
                "prediction_restoration": prediction_reductions,
                "dependency_restoration": dependency_reductions,
            }
        ).dropna()
        rho = None
        if (
            len(frame) >= 2
            and frame["prediction_restoration"].nunique() > 1
            and frame["dependency_restoration"].nunique() > 1
        ):
            rho = float(
                frame["prediction_restoration"].corr(
                    frame["dependency_restoration"], method="spearman"
                )
            )
        associations[patch_name] = {
            "spearman_prediction_vs_dependency_restoration": rho,
            "prediction_restoration": distribution_record(
                frame["prediction_restoration"].tolist(), 20261013
            ),
            "dependency_restoration": distribution_record(
                frame["dependency_restoration"].tolist(), 20261014
            ),
        }

    cases = data.get("cases", [])
    joint_name = "candidate_content_time_and_root_query"
    has_frozen_subtree_patch = "neighbor_subtree_representation" in patch_names
    failures = (
        {
            case["target_event_id"]
            for case in cases
            if case.get("patches", {}).get("neighbor_subtree_representation", {}).get(
                "dependency_distance_absolute_reduction", 0.0
            )
            <= 0.0
        }
        if has_frozen_subtree_patch
        else set()
    )
    rescued = (
        [
            case["target_event_id"]
            for case in cases
            if case.get("target_event_id") in failures
            and case.get("patches", {}).get(joint_name, {}).get(
                "dependency_distance_absolute_reduction", 0.0
            )
            > 0.0
        ]
        if has_frozen_subtree_patch
        else []
    )
    return {
        "status": "complete",
        "case_count": data.get("case_count", len(cases)),
        "identity_gates_passed": data.get("all_identity_gates_passed"),
        "restoration_quadrants": quadrants,
        "continuous_restoration": associations,
        "frozen_candidate_subtree_failures": {
            "status": "complete" if has_frozen_subtree_patch else "not_available_in_joint_artifact",
            "count": len(failures),
            "target_event_ids": sorted(failures),
            "joint_path_rescued_count": len(rescued),
            "joint_path_rescued_target_event_ids": sorted(rescued),
            "descriptive_gate_at_least_6_of_12": len(failures) == 12 and len(rescued) >= 6,
        },
        "source": _public(loaded),
    }


def _controlled(loaded: dict[str, Any]) -> dict[str, Any]:
    if loaded["availability"] != "available":
        return {"status": "missing", "source": _public(loaded)}
    data = loaded["data"]
    cases = [case for case in data.get("cases", []) if case.get("eligible")]
    interaction = [case["factorial_raw_effect_interaction"]["l1_magnitude"] for case in cases]
    permutation_names = ("cyclic_shift", "reverse", "seeded_random")
    per_permutation: dict[str, Any] = {}
    supported_cases = 0
    for name in permutation_names:
        values = [
            case["content_lag_mismatch"][name]["profile_change_from_original_binding"][
                "normalized_l1"
            ]
            for case in cases
        ]
        per_permutation[name] = distribution_record(values, 20261013 + len(per_permutation))
    for case in cases:
        mismatches = [
            case["content_lag_mismatch"][name]["profile_change_from_original_binding"][
                "normalized_l1"
            ]
            for name in permutation_names
        ]
        joint_null = max(
            gate["joint_permutation_identity_error"]
            for gate in case.get("permutation_gates", {}).values()
        )
        supported_cases += int(float(np.median(mismatches)) > max(1e-5, joint_null))
    preregistered_passed = sum(
        case.get("identity_gates", {}).get("passed_at_preregistered_tolerance") is True
        for case in cases
    )
    support = proportion_record(supported_cases, len(cases))
    return {
        "status": "complete",
        "requested_case_count": data.get("requested_case_count"),
        "eligible_case_count": len(cases),
        "eligibility_coverage": None
        if not data.get("requested_case_count")
        else len(cases) / data["requested_case_count"],
        "factorial_conditions": data.get("summary"),
        "factorial_raw_effect_interaction_l1": distribution_record(interaction, 20261013),
        "binding": {
            "operationalization": (
                "case median normalized-L1 over three mismatched bindings exceeds "
                "max(1e-5, joint-permutation identity error)"
            ),
            "mismatch_distributions": per_permutation,
            "supported_cases": support,
            "majority_gate_passed": bool(support["proportion"] is not None and support["proportion"] > 0.5),
        },
        "identity": {
            "all_execution_gates_passed": data.get("all_identity_gates_passed"),
            "preregistered_2e-6_passed": proportion_record(preregistered_passed, len(cases)),
        },
        "source": _public(loaded),
    }


def _experiment_summary(loaded: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    if loaded["availability"] != "available":
        return {"status": "missing", "source": _public(loaded)}
    data = loaded["data"]
    result = {"status": "complete", "source": _public(loaded)}
    for field in fields:
        result[field] = data.get(field)
    return result


def _panel_summary(loaded: dict[str, Any]) -> dict[str, Any]:
    result = _experiment_summary(loaded, ("valid_case_count", "identity_gate", "summary"))
    if loaded["availability"] == "available":
        result["natural_equifinality"] = _equifinality(loaded["data"])
    return result


def _subtree_summary(loaded: dict[str, Any]) -> dict[str, Any]:
    result = _experiment_summary(
        loaded, ("case_count", "all_identity_gates_passed", "summary")
    )
    if loaded["availability"] == "available":
        result["mediation_gate"] = _mediation_gate(loaded["data"])
    return result


def _failure_cases(dataset: str, loaded: dict[str, Any], limit: int = 5) -> dict[str, Any]:
    if loaded["availability"] != "available":
        return {"status": "missing", "source": _public(loaded)}
    rows = []
    for case in loaded["data"].get("cases", []):
        patch = case.get("patches", {}).get("full_subtree_inputs")
        if patch is None:
            continue
        rows.append(
            {
                "dataset": dataset,
                "target_event_id": case.get("target_event_id"),
                "root_side": case.get("root_side"),
                "panel_size": len(case.get("panel_event_ids", [])),
                "absolute_prediction_change": case.get("absolute_prediction_change"),
                "original_dependency_distance": case.get("original_dependency_profile", {}).get(
                    "normalized_l1"
                ),
                "absolute_reduction": patch.get("dependency_distance_absolute_reduction"),
                "relative_recovery": patch.get("dependency_distance_recovery"),
            }
        )
    ordered = sorted(rows, key=lambda row: row["absolute_reduction"])
    closest = sorted(rows, key=lambda row: abs(row["absolute_reduction"]))[:limit]
    return {
        "status": "complete",
        "reversed": ordered[:limit],
        "null_closest_to_zero": closest,
        "strongest_positive": list(reversed(ordered[-limit:])),
        "nonpositive_count": sum(row["absolute_reduction"] <= 0.0 for row in rows),
        "source": _public(loaded),
    }


def build_closure_summary(results_dir: Path) -> dict[str, Any]:
    loaded = {key: _load(results_dir, key) for key in DEFAULT_FILENAMES}
    return {
        "schema_version": 2,
        "definitions": {
            "phenomenon": "sampling-gated historical dependency recomposition",
            "protocol_natural_equifinality": (
                "absolute crossing logit change <= 0.1 and crossing normalized-L1 >= 0.1"
            ),
            "control_adjusted_equifinality_robustness": (
                "absolute crossing logit change <= 0.1, same-sign crossing logits, "
                "both deletion-profile L1 norms >= 1e-3, and crossing normalized-L1 "
                "minus max control normalized-L1 >= 0.1"
            ),
            "four_condition_definition_is_not_the_preregistered_primary": True,
            "restoration_quadrants_are_not_equifinality_prevalence": True,
        },
        "base_gates": {
            "wikipedia": _dataset_gate(loaded["wikipedia_base"], loaded["wikipedia_subtree"]),
            "reddit": _dataset_gate(loaded["reddit_base"], loaded["reddit_subtree"]),
        },
        "joint_path": {
            "wikipedia": _joint_path(loaded["wikipedia_joint_path"]),
            "reddit": _joint_path(loaded["reddit_joint_path"]),
        },
        "controlled_factorial_and_binding": {
            "wikipedia": _controlled(loaded["wikipedia_controlled"]),
            "reddit": _controlled(loaded["reddit_controlled"]),
        },
        "k_specific": {
            "k5": {
                "base": _experiment_summary(loaded["k5_base"], ("valid_case_count", "identity_gate", "summary")),
                "fixed_window": _experiment_summary(loaded["k5_fixed_window"], ("case_count", "summary")),
            },
            "k20": {
                "base": _experiment_summary(loaded["k20_base"], ("valid_case_count", "identity_gate", "summary")),
                "fixed_window": _experiment_summary(loaded["k20_fixed_window"], ("case_count", "summary")),
            },
            "matched_same_cases": _experiment_summary(
                loaded["matched_k"],
                ("executed_case_count", "identity_gates_by_k", "panel_contract", "summary"),
            ),
        },
        "full_panel_and_fixed_window": {
            dataset: {
                "full_panel": _panel_summary(loaded[f"{dataset}_full_panel"]),
                "fixed_window": _experiment_summary(loaded[f"{dataset}_fixed_window"], ("case_count", "summary")),
                "first20_subtree_mediation": _subtree_summary(
                    loaded[f"{dataset}_full_panel_subtree"]
                ),
            }
            for dataset in ("wikipedia", "reddit")
        },
        "tgn_memory_neighborhood_interference": {
            "discovery20": _experiment_summary(
                loaded["tgn_batch20"],
                ("estimand", "identity_tolerance", "selection_manifest", "summary"),
            ),
            "prospective100_with_holdout80": _experiment_summary(
                loaded["tgn_batch100"],
                (
                    "estimand",
                    "identity_tolerance",
                    "selection_manifest",
                    "summary",
                    "prospective_split",
                ),
            ),
        },
        "failure_cases": {
            "wikipedia": _failure_cases("wikipedia", loaded["wikipedia_subtree"]),
            "reddit": _failure_cases("reddit", loaded["reddit_subtree"]),
        },
        "missing_artifacts": [
            {"key": key, **_public(value)}
            for key, value in loaded.items()
            if value["availability"] != "available"
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize TGAT mechanism-closure evidence.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = build_closure_summary(args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
