"""One frozen overlap condition and case-weighted diagnostic comparisons."""
from __future__ import annotations

import json

import numpy as np

from .exact_cancellation import PROTOCOL, RESULTS, SEED, read_plans
from .model import sha256_file
from .tgat_why import _save


FEATURES = ["log_path_count", "log_pair_frequency", "log_focal_change_budget", "log_other_change_budget"]


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -35, 35)))


def fit_logistic(cases, with_overlap):
    x, y, weights = [], [], []
    for rows in cases:
        for row in rows:
            x.append(row["controls"] + ([row["score"]] if with_overlap else []))
            y.append(row["label"])
            weights.append(1 / len(rows))
    x, y, weights = np.asarray(x), np.asarray(y, dtype=float), np.asarray(weights)
    weights /= weights.sum()
    mean = np.sum(x * weights[:, None], axis=0)
    scale = np.sqrt(np.sum((x - mean) ** 2 * weights[:, None], axis=0))
    scale[scale < 1e-12] = 1
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    beta = np.zeros(design.shape[1])
    for _ in range(2000):
        gradient = design.T @ (weights * (sigmoid(design @ beta) - y))
        gradient[1:] += .01 * beta[1:]
        beta -= .1 * gradient
    return {"features": FEATURES + (["surrounding_overlap"] if with_overlap else []),
            "mean": mean.tolist(), "scale": scale.tolist(), "intercept": float(beta[0]),
            "coefficients": beta[1:].tolist(), "iterations": 2000, "step": .1, "l2": .01,
            "eligible_queries": sum(bool(rows) for rows in cases), "event_count": len(y),
            "development_case_weighted_brier": float(np.sum(weights * (sigmoid(design @ beta) - y) ** 2))}


def predict(model, controls, score):
    values = np.asarray(controls + ([score] if len(model["features"]) == 5 else []))
    scaled = (values - np.asarray(model["mean"])) / np.asarray(model["scale"])
    return float(sigmoid(model["intercept"] + np.dot(scaled, model["coefficients"])))


def rows_from(plans, outcomes):
    cases = []
    for p, y in zip(plans["cases"], outcomes["cases"]):
        if p["probe"]["target"]["event_id"] != y["target_event_id"]:
            raise RuntimeError("Condition case alignment changed")
        rows = []
        for event in p["panel"]:
            features = p["events"][str(event)]
            if features["eligible"]:
                rows.append({"event_id": event, "controls": features["control_features"], "score": features["overlap"],
                             "label": bool(y["contexts"]["old"][str(event)]["physical"]["qualified"])})
        cases.append(rows)
    return cases


def clustered_auc(cases, score_key):
    """Exact positive-negative wins, resampling whole query clusters."""
    n = len(cases)
    positives = [np.array([row[score_key] for row in rows if row["label"]]) for rows in cases]
    negatives = [np.array([row[score_key] for row in rows if not row["label"]]) for rows in cases]
    pc, nc = np.array(list(map(len, positives))), np.array(list(map(len, negatives)))
    wins = np.zeros((n, n))
    for i, positive in enumerate(positives):
        for j, negative in enumerate(negatives):
            if len(positive) and len(negative):
                wins[i, j] = np.sum(positive[:, None] > negative) + .5 * np.sum(positive[:, None] == negative)
    denominator = pc.sum() * nc.sum()
    if not denominator:
        return {"auc": None, "cluster_bootstrap_95_interval": None, "positive_events": int(pc.sum()), "negative_events": int(nc.sum())}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n, (10000, n))
    counts = np.zeros((10000, n))
    np.add.at(counts, (np.repeat(np.arange(10000), n), draws.ravel()), 1)
    denominators = (counts @ pc) * (counts @ nc)
    numerators = np.einsum("bi,ij,bj->b", counts, wins, counts, optimize=True)
    values = numerators[denominators > 0] / denominators[denominators > 0]
    return {"auc": float(wins.sum() / denominator), "cluster_bootstrap_95_interval": np.quantile(values, [.025,.975]).tolist(),
            "positive_events": int(pc.sum()), "negative_events": int(nc.sum())}


def fit():
    eligibility = json.loads((RESULTS / "tgat_exact_cancellation_analysis.json").read_text())
    if not eligibility["prospective_stage_eligible"]:
        raise RuntimeError("Predeclared exact-cancellation gates do not authorize a new-query condition test")
    cases, inputs = [], {}
    for dataset in ("wikipedia", "reddit"):
        p, _ = read_plans(dataset)
        path = RESULTS / f"{dataset}_exact_cancellation_outcomes.json"
        y = json.loads(path.read_text())
        cases += rows_from(p, y)
        for file in (path, RESULTS / f"{dataset}_exact_cancellation_plans.json"):
            inputs[str(file)] = sha256_file(file)
    output = RESULTS / "tgat_cancellation_condition_models.json"
    if output.exists():
        raise RuntimeError("Never overwrite fitted diagnostic models")
    models = {"baseline": fit_logistic(cases, False), "with_overlap": fit_logistic(cases, True)}
    _save(output, {"models": models, "inputs_sha256": inputs, "source_sha256": sha256_file(__file__),
                   "protocol_sha256": sha256_file(PROTOCOL), "thresholds": {
                       dataset: eligibility["datasets"][dataset]["overlap_development_median"] for dataset in ("wikipedia","reddit")}})
    print(json.dumps({"model_file_sha256":sha256_file(output),"overlap_coefficient":models["with_overlap"]["coefficients"][-1],
                      "development_brier":{name:model["development_case_weighted_brier"] for name,model in models.items()}},indent=2))


if __name__ == "__main__":
    fit()
