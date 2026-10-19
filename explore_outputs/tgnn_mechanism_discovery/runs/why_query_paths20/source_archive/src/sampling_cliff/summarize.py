from __future__ import annotations

import math

import numpy as np


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total == 0:
        return [0.0, 1.0]
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def proportion_record(successes: int, total: int) -> dict:
    return {
        "successes": successes,
        "total": total,
        "proportion": None if total == 0 else successes / total,
        "wilson_95_interval": wilson_interval(successes, total),
    }


def distribution_record(values: list[float], seed: int) -> dict:
    if not values:
        return {"count": 0}
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(10000, len(array)), replace=True)
    bootstrap_medians = np.median(samples, axis=1)
    return {
        "count": len(values),
        "median": float(np.median(array)),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "median_bootstrap_95_interval": [
            float(np.quantile(bootstrap_medians, 0.025)),
            float(np.quantile(bootstrap_medians, 0.975)),
        ],
    }


def summarize_cases(cases: list[dict], seed: int = 0) -> dict:
    path_changed = 0
    prediction_stable = 0
    prediction_jump_excess = 0
    profiled = 0
    dependency_switch = 0
    decoupling_candidate = 0
    logit_excesses = []
    dependency_excesses = []
    rbo_excesses = []
    for case in cases:
        comparisons = case["comparisons"]
        crossing = comparisons["crossing"]
        control_logit = max(
            comparisons["outside_control"]["absolute_logit_change"],
            comparisons["inside_control"]["absolute_logit_change"],
        )
        if crossing["occurrence_symmetric_difference"] > 0:
            path_changed += 1
        stable = crossing["absolute_logit_change"] <= 0.1
        prediction_stable += int(stable)
        prediction_jump_excess += int(
            crossing["absolute_logit_change"] - control_logit >= 0.1
        )
        logit_excesses.append(crossing["absolute_logit_change"] - control_logit)
        profile = case.get("dependency_profile")
        if profile is None:
            continue
        profiled += 1
        profile_comparisons = profile["comparisons"]
        dependency_excess = profile_comparisons["crossing"]["normalized_l1"] - max(
            profile_comparisons["outside_control"]["normalized_l1"],
            profile_comparisons["inside_control"]["normalized_l1"],
        )
        switched = dependency_excess >= 0.1
        dependency_excesses.append(dependency_excess)
        dependency_switch += int(switched)
        crossing_rbo = profile_comparisons["crossing"]["rbo_switch"]
        control_rbo = max(
            profile_comparisons["outside_control"]["rbo_switch"],
            profile_comparisons["inside_control"]["rbo_switch"],
        )
        rbo_excess = crossing_rbo - control_rbo
        rbo_excesses.append(rbo_excess)
        outside_logit = case["conditions"]["crossing_outside"]["logit"]
        inside_logit = case["conditions"]["crossing_inside"]["logit"]
        effects = profile["effects"]
        outside_norm = sum(abs(value) for value in effects["crossing_outside"].values())
        inside_norm = sum(abs(value) for value in effects["crossing_inside"].values())
        decoupled = (
            stable
            and outside_logit * inside_logit >= 0.0
            and crossing_rbo >= 0.5
            and rbo_excess >= 0.25
            and outside_norm >= 1e-3
            and inside_norm >= 1e-3
        )
        decoupling_candidate += int(decoupled)
    total = len(cases)
    result = {
        "thresholds": {
            "prediction_stable_absolute_logit": 0.1,
            "prediction_jump_excess_over_max_control": 0.1,
            "dependency_switch_normalized_l1_excess_over_max_control": 0.1,
            "decoupling_crossing_rbo_switch": 0.5,
            "decoupling_rbo_excess_over_max_control": 0.25,
            "decoupling_minimum_profile_l1_norm": 0.001,
        },
        "all_valid_cases": {
            "path_changed": proportion_record(path_changed, total),
            "prediction_stable": proportion_record(prediction_stable, total),
            "prediction_jump_excess": proportion_record(prediction_jump_excess, total),
        },
        "uniform_profile_sample": {
            "dependency_switch": proportion_record(dependency_switch, profiled),
            "prediction_dependency_decoupling_candidate": proportion_record(
                decoupling_candidate, profiled
            ),
        },
        "continuous_contrasts": {
            "logit_excess_over_max_control": distribution_record(logit_excesses, seed),
            "dependency_normalized_l1_excess_over_max_control": distribution_record(
                dependency_excesses, seed + 1
            ),
            "rbo_switch_excess_over_max_control": distribution_record(
                rbo_excesses, seed + 2
            ),
        },
    }
    primary = result["continuous_contrasts"][
        "dependency_normalized_l1_excess_over_max_control"
    ]
    positive = sum(value > 0.0 for value in dependency_excesses)
    positive_record = proportion_record(positive, len(dependency_excesses))
    result["primary_continuation_gate"] = {
        "metric": "dependency_normalized_l1_excess_over_max_control",
        "criteria": {
            "median_bootstrap_95_lower_gt_zero": True,
            "positive_proportion_gte": 0.60,
            "median_gte": 0.10,
        },
        "positive_excess": positive_record,
        "passed": bool(
            primary.get("median_bootstrap_95_interval", [float("-inf")])[0] > 0.0
            and positive_record["proportion"] is not None
            and positive_record["proportion"] >= 0.60
            and primary.get("median", float("-inf")) >= 0.10
        ),
    }
    return result
