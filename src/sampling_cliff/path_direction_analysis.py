"""Case-clustered signed-prediction and preselected intervention evaluation."""
from __future__ import annotations

import json
import numpy as np

from .history_prediction import rho
from .model import sha256_file
from .path_direction import BASE, SEED, TOL
from .tgat_why import _save


def clustered_metric(cases, target, prediction):
    correct, total, maes, mses, nonempty, correlations = [], [], [], [], [], []
    confusion = np.zeros((3, 3), dtype=int)
    positive, negative = 0, 0
    for rows in cases:
        y = np.array([row[target] for row in rows], dtype=float)
        p = np.array([row[prediction] for row in rows], dtype=float)
        meaningful = np.abs(y) >= TOL
        correct.append(int(np.sum(np.sign(y[meaningful]) == np.sign(p[meaningful]))))
        total.append(int(meaningful.sum()))
        maes.append(float(np.abs(y - p).mean()) if len(y) else 0.)
        mses.append(float(((y - p) ** 2).mean()) if len(y) else 0.)
        nonempty.append(len(y) > 0)
        value = rho(y, p) if len(y) > 1 else None
        if value is not None:
            correlations.append(value)
        actual_class = np.where(np.abs(y) < TOL, 1, np.where(y > 0, 2, 0))
        pred_class = np.where(np.abs(p) < TOL, 1, np.where(p > 0, 2, 0))
        np.add.at(confusion, (actual_class, pred_class), 1)
        positive += int(np.sum(y >= TOL))
        negative += int(np.sum(y <= -TOL))
    totals, successes = np.asarray(total), np.asarray(correct)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(cases), size=(10000, len(cases)))
    denominators = totals[draws].sum(1)
    valid = denominators > 0
    values = successes[draws].sum(1)[valid] / denominators[valid]
    ci = np.quantile(values, [.025, .975]).tolist() if len(values) else None
    n = int(totals.sum())
    class_denominator = confusion.sum(1)
    return {"meaningful_events": n, "meaningful_contexts": int(np.sum(totals > 0)),
            "correct_directions": int(successes.sum()),
            "direction_accuracy": float(successes.sum() / n) if n else None,
            "cluster_bootstrap_95_interval": ci,
            "all_event_mae_case_mean": float(np.mean(np.asarray(maes)[nonempty])) if any(nonempty) else None,
            "all_event_rmse_case_weighted": float(np.sqrt(np.mean(np.asarray(mses)[nonempty]))) if any(nonempty) else None,
            "negative_meaningful": negative, "positive_meaningful": positive,
            "majority_sign_reference": max(positive, negative) / n if n else None,
            "three_class_confusion": confusion.tolist(),
            "three_class_accuracy": float(np.trace(confusion) / max(confusion.sum(), 1)),
            "three_class_balanced_accuracy": float(np.mean(np.diag(confusion)[class_denominator > 0]
                                                            / class_denominator[class_denominator > 0])) if np.any(class_denominator) else None,
            "case_mean_rank_correlation": float(np.mean(correlations)) if correlations else None,
            "rank_context_count": len(correlations)}


def paired_mae(cases, target, candidate, reference):
    values = np.array([np.mean([abs(row[target] - row[reference]) - abs(row[target] - row[candidate])
                               for row in rows]) if rows else 0. for rows in cases])
    rng = np.random.default_rng(SEED)
    boot = rng.choice(values, (10000, len(values))).mean(1)
    return {"case_mean_mae_improvement": float(values.mean()),
            "cluster_bootstrap_95_interval": np.quantile(boot, [.025, .975]).tolist()}


def derive_case(planned, actual):
    outside, inside = actual["effects"]["crossing_outside"], actual["effects"]["crossing_inside"]
    rows = []
    for event in planned["panel"]:
        key = str(event)
        predicted = planned["cross"][key]
        full = inside[key] - outside[key]
        rows.append({"event_id": event, "history_actual": full - predicted["frozen"],
            "history_all": predicted["history"], "history_value": predicted["value_only"] - predicted["frozen"],
            "history_no_value": predicted["no_value"] - predicted["frozen"],
            "history_scrambled": predicted["scrambled_history"], "history_zero": 0.,
            "full_actual": full, "full_all": predicted["all"], "full_frozen": predicted["frozen"],
            "full_value": predicted["value_only"], "full_no_value": predicted["no_value"],
            "importance_actual": abs(inside[key]) - abs(outside[key]),
            "importance_all": predicted["importance"],
            "count_change": predicted["count_change"], "exposure_change": predicted["exposure_change"],
            **planned["strata"][key]})
    return rows


def intervention_row(planned, actual):
    chosen = planned["intervention"]
    if chosen is None:
        return None
    event, key = chosen["focal_event_id"], str(chosen["focal_event_id"])
    original_frozen = planned["cross"][key]["frozen"]
    original = (actual["effects"]["crossing_inside"][key]
                - actual["effects"]["crossing_outside"][key] - original_frozen)
    new_frozen = (chosen["predictions"]["crossing_inside"]["events"][key]["frozen"]
                  - planned["predictions"]["crossing_outside"]["events"][key]["frozen"])
    rebound = (actual["intervention"]["effects"]["crossing_inside"]
               - actual["intervention"]["effects"]["crossing_outside"] - new_frozen)
    corresponding = (abs(original) >= TOL and abs(rebound) >= TOL
                     and np.sign(original) == np.sign(chosen["predicted_original"])
                     and np.sign(rebound) == np.sign(chosen["predicted_rebound"]))
    inside_diff = (rebound - original)
    control_org_diff = (actual["intervention"]["effects"]["inside_control"]
                       - actual["effects"]["inside_control"][key]
                       - (chosen["predictions"]["inside_control"]["events"][key]["frozen"]
                          - planned["predictions"]["inside_control"]["events"][key]["frozen"]))
    time_control = control_org_diff - inside_diff
    return {"target_event_id": planned["probe"]["target"]["event_id"], "event_id": event,
            "predicted_flip": chosen["predicted_flip"], "corresponding_flip": bool(chosen["predicted_flip"] and corresponding),
            "any_actual_flip": bool(original * rebound < 0 and min(abs(original), abs(rebound)) >= TOL),
            "original_actual": original, "rebound_actual": rebound,
            "predicted_shift": chosen["predicted_shift"], "actual_shift": rebound - original,
            "inside_control_shift": time_control,
            "control_adjusted_shift_norm": abs(inside_diff) - abs(time_control)}


def flip_record(rows):
    selected = [row for row in rows if row["predicted_flip"]]
    if not selected:
        return {"count": 0, "successes": 0, "success_rate": None, "bootstrap_95_interval": None}
    values = np.array([row["corresponding_flip"] for row in selected], dtype=float)
    rng = np.random.default_rng(SEED)
    boot = rng.choice(values, (10000, len(values))).mean(1)
    return {"count": len(values), "successes": int(values.sum()), "success_rate": float(values.mean()),
            "bootstrap_95_interval": np.quantile(boot, [.025, .975]).tolist()}


def summarize_split(predicted, actual):
    if [row["probe"]["target"]["event_id"] for row in predicted] != [row["target_event_id"] for row in actual]:
        raise RuntimeError("Prediction/outcome case alignment changed")
    cases = [derive_case(p, a) for p, a in zip(predicted, actual)]
    natural = {"history": {}, "full": {}, "importance": {}}
    for name, score in (("all", "history_all"), ("value_only", "history_value"),
                        ("no_value", "history_no_value"), ("scrambled", "history_scrambled"), ("frozen", "history_zero")):
        natural["history"][name] = clustered_metric(cases, "history_actual", score)
    for name, score in (("all", "full_all"), ("value_only", "full_value"),
                        ("no_value", "full_no_value"), ("frozen", "full_frozen")):
        natural["full"][name] = clustered_metric(cases, "full_actual", score)
    natural["importance"] = {name: clustered_metric(cases, "importance_actual", score)
                             for name, score in (("all", "importance_all"), ("path_count", "count_change"),
                                                 ("attention_exposure", "exposure_change"))}
    improvement = paired_mae(cases, "history_actual", "history_all", "history_scrambled")
    frozen_improvement = paired_mae(cases, "full_actual", "full_all", "full_frozen")
    strata = {name: clustered_metric([[row for row in rows if row[name]] for rows in cases],
                                   "history_actual", "history_all") for name in ("ancestor", "root", "deep_only", "shared")}
    interventions = [value for p, a in zip(predicted, actual) if (value := intervention_row(p, a)) is not None]
    flips = flip_record(interventions)
    shift = clustered_metric([[row] for row in interventions], "actual_shift", "predicted_shift") if interventions else None
    route_cases = {route: [] for route in ("value", "root")}
    for p, a in zip(predicted, actual):
        for route in route_cases:
            rows = []
            for event in p["diagnostic_ids"]:
                key = str(event)
                actual_path = a["path_clamps"]["crossing_inside"][key][route] - a["path_clamps"]["crossing_outside"][key][route]
                predicted_path = (p["predictions"]["crossing_inside"]["events"][key][route]
                                  - p["predictions"]["crossing_outside"]["events"][key][route])
                rows.append({"actual": actual_path, "predicted": predicted_path})
            route_cases[route].append(rows)
    routes = {name: clustered_metric(rows, "actual", "predicted") for name, rows in route_cases.items()}
    primary = natural["history"]["all"]
    gate = bool(primary["meaningful_contexts"] >= 30 and primary["direction_accuracy"] >= .65
                and primary["cluster_bootstrap_95_interval"][0] > .50
                and improvement["cluster_bootstrap_95_interval"][0] > 0)
    intervention_gate = bool(gate and flips["count"] >= 20 and flips["success_rate"] >= .60
                             and flips["bootstrap_95_interval"][0] > .50)
    return {"case_count": len(cases), "event_count": sum(map(len, cases)), "natural": natural,
            "strata": strata, "mae_improvement_over_scrambled": improvement,
            "full_mae_improvement_over_frozen": frozen_improvement,
            "matched_intervention_count": len(interventions), "flips": flips,
            "intervention_shift": shift, "path_clamps": routes,
            "natural_gate": gate, "directed_intervention_gate": intervention_gate,
            "intervention_rows": interventions,
            "control_adjusted_shift_median": float(np.median([row["control_adjusted_shift_norm"] for row in interventions])) if interventions else None}


def analyze():
    result = {"datasets": {}}
    for dataset in ("wikipedia", "reddit"):
        predictions_path = BASE / f"results/{dataset}_path_direction_predictions.json"
        actual_path = BASE / f"results/{dataset}_path_direction_outcomes.json"
        predictions = json.loads(predictions_path.read_text())
        actual = json.loads(actual_path.read_text())
        smoke = json.loads((BASE / f"results/{dataset}_path_direction_smoke2.json").read_text())
        if smoke["holdout"] != actual["holdout"][:2]:
            raise RuntimeError("Smoke/full reproducibility failed")
        result["datasets"][dataset] = {split: summarize_split(predictions[split], actual[split])
                                       for split in ("development", "holdout")}
        result["datasets"][dataset].update({"predictions_sha256": sha256_file(predictions_path),
            "outcomes_sha256": sha256_file(actual_path), "smoke_exact_repeat": True,
            "maximum_errors": {name: max(row["maximum_errors"][name] for split in ("development", "holdout")
                                          for row in actual[split]) for name in actual["holdout"][0]["maximum_errors"]}})
    result["replicated_natural_direction"] = all(row["holdout"]["natural_gate"] for row in result["datasets"].values())
    result["replicated_directed_intervention"] = all(row["holdout"]["directed_intervention_gate"] for row in result["datasets"].values())
    _save(BASE / "results/tgat_path_direction_analysis.json", result)
    print(json.dumps({name: {"natural_gate": row["holdout"]["natural_gate"],
                            "directed_intervention_gate": row["holdout"]["directed_intervention_gate"]}
                      for name, row in result["datasets"].items()}), flush=True)
