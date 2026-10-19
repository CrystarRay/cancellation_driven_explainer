"""Fixed predictors, locked prospective predictions, and query-cluster audit."""
from __future__ import annotations

import argparse
import json
import math
import time

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from experiment import (AUGMENTED, DATASETS, HERE, ROOT, SEED, SIMPLE, STRENGTH,
    _load, check_lock, features_case, outcomes_case, priority, read, save,
    sha256_file, stamp)

GROUPS = {"simple": SIMPLE, "strength": STRENGTH, "augmented": AUGMENTED}


def flatten(dataset, cohort, outcomes=False):
    feature = read(HERE / dataset / f"{cohort}_features.json")["cases"]
    outcome = read(HERE / dataset / f"{cohort}_outcomes.json")["cases"] if outcomes else None
    result = []
    for index, case in enumerate(feature):
        actual = outcome[index] if outcomes else None
        if actual is not None:
            assert actual["target_event_id"] == case["target_event_id"]
            lookup = {r["event_id"]: r for r in actual["rows"]}
        for row in case["rows"]:
            item = {"target": case["target_event_id"], "event": row["event_id"],
                    "features": row["features"], "weight": 1. / len(case["rows"])}
            if actual is not None:
                item["y"] = lookup[row["event_id"]]["y"]
            result.append(item)
    return result


def matrix(rows, names):
    return np.array([[row["features"][name] for name in names] for row in rows], dtype=float)


def tree():
    return ExtraTreesRegressor(n_estimators=256, max_depth=6, min_samples_leaf=10,
                               max_features=1., random_state=SEED, n_jobs=1)


def predict(bundle, rows):
    x = matrix(rows, bundle["names"])
    if bundle.get("scaler") is not None:
        x = bundle["scaler"].transform(x)
    return np.maximum(0., bundle["model"].predict(x))


def fit():
    check_lock()
    # Prevent any refitting after confirmation outcomes, even from one dataset.
    assert not any((HERE / d / "confirmation_outcomes.json").exists() for d in DATASETS)
    files = [HERE / "source_lock.json"]
    for dataset in DATASETS:
        dev = flatten(dataset, "development", True)
        held = flatten(dataset, "confirmation", False)
        weights = np.array([r["weight"] for r in dev])
        y = np.array([r["y"] for r in dev])
        bundles, predictions = {}, {}
        for family in ("ridge", "trees"):
            for group, names in GROUPS.items():
                name = f"{family}_{group}"
                x = matrix(dev, names)
                scaler = None
                if family == "ridge":
                    scaler = StandardScaler().fit(x, sample_weight=weights)
                    x = scaler.transform(x)
                    model = Ridge(alpha=10.)
                else:
                    model = tree()
                model.fit(x, y, sample_weight=weights)
                bundles[name] = {"names": names, "scaler": scaler, "model": model}
                predictions[name] = predict(bundles[name], held).tolist()
        r_model = tree().fit(matrix(dev, STRENGTH), matrix(dev, ["release_fraction"]).ravel(),
                             sample_weight=weights)
        bundles["release_from_strength"] = {"names": STRENGTH, "scaler": None, "model": r_model}
        predictions["release_from_strength"] = predict(bundles["release_from_strength"], held).tolist()
        constant = float(np.average(y, weights=weights))
        predictions["constant"] = [constant] * len(held)
        model_path = HERE / dataset / "models.joblib"
        if model_path.exists():
            raise RuntimeError("Never overwrite fitted predictors")
        joblib.dump(bundles, model_path)
        prediction_path = HERE / dataset / "predictions.json"
        save(prediction_path, {"created_at": stamp(), "keys": [[r["target"], r["event"]] for r in held],
            "predictions": predictions, "development_query_mean_y": constant,
            "development_rows": len(dev), "confirmation_rows": len(held),
            "source_lock_sha256": sha256_file(HERE / "source_lock.json")})
        files += [model_path, prediction_path, HERE / dataset / "development_outcomes.json",
                  HERE / dataset / "development_features.json", HERE / dataset / "confirmation_features.json"]
    save(HERE / "prediction_lock.json", {"created_at": stamp(),
        "files": {str(p.relative_to(HERE)): sha256_file(p) for p in files}})
    print("All models and BOTH datasets' confirmation predictions locked before confirmation outcomes.", flush=True)


def cluster_means(rows, values):
    grouped = {}
    for row, value in zip(rows, values):
        grouped.setdefault(row["target"], []).append(float(value))
    return np.array([np.mean(v) for v in grouped.values()])


def interval(query_values):
    values = np.asarray(query_values, dtype=float)
    if not len(values):
        return {"mean": None, "ci95": None, "queries": 0}
    rng = np.random.default_rng(SEED)
    sampled = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return {"mean": float(np.mean(values)), "ci95": np.quantile(sampled, [.025, .975]).tolist(),
            "queries": len(values)}


def summarize(dataset):
    rows = flatten(dataset, "confirmation", True)
    saved = read(HERE / dataset / "predictions.json")
    assert saved["keys"] == [[r["target"], r["event"]] for r in rows]
    y = np.array([r["y"] for r in rows])
    predictions = {k: np.array(v) for k, v in saved["predictions"].items()}
    errors = {name: cluster_means(rows, (pred - y) ** 2)
              for name, pred in predictions.items() if name != "release_from_strength"}
    scores = {name: {"mse": float(np.mean(value)),
                    "mae": float(np.mean(cluster_means(rows, abs(predictions[name] - y))))}
              for name, value in errors.items()}
    comparison = {}
    for family in ("ridge", "trees"):
        a, b = errors[f"{family}_strength"], errors[f"{family}_augmented"]
        record = interval(a - b)
        record["relative_mse_reduction_percent"] = float(100. * np.mean(a - b) / np.mean(a)) if np.mean(a) else None
        comparison[family] = record
    r = np.array([row["features"]["release_fraction"] for row in rows])
    residual_r = r - predictions["release_from_strength"]
    residual_y = y - predictions["trees_strength"]
    direction = interval(cluster_means(rows, residual_r * residual_y))
    direction["residual_r_mean_square"] = float(np.mean(cluster_means(rows, residual_r ** 2)))
    direction["residual_slope"] = direction["mean"] / max(direction["residual_r_mean_square"], 1e-12)
    gate = bool(direction["queries"] >= 30 and direction["ci95"][0] > 0 and
                all(record["ci95"][0] > 0 for record in comparison.values()))
    return {"eligible_queries": direction["queries"], "event_query_pairs": len(rows),
            "mean_y": interval(cluster_means(rows, y)), "scores": scores,
            "strength_minus_augmented_mse": comparison, "positive_direction": direction,
            "gate": gate}


def audit():
    check_lock()
    locked = read(HERE / "prediction_lock.json")
    for relative, digest in locked["files"].items():
        assert sha256_file(HERE / relative) == digest, relative
    record = {"created_at": stamp(), "datasets": {}}
    for dataset in DATASETS:
        plan = read(HERE / dataset / "plan.json")
        dev_ids = {c["probe"]["target"]["event_id"] for c in plan["cohorts"]["development"]}
        held_ids = {c["probe"]["target"]["event_id"] for c in plan["cohorts"]["confirmation"]}
        held_contexts = {c["probe"]["context_node"] for c in plan["cohorts"]["confirmation"]}
        assert len(dev_ids) == 40 and len(held_ids) == len(held_contexts) == 60
        assert not dev_ids & held_ids and not held_ids & set(plan["excluded_targets"])
        assert not held_contexts & set(plan["excluded_contexts"])
        for relative, digest in plan["prior_inputs"].items():
            assert sha256_file(ROOT / relative) == digest, relative
        maximum = {"raw_algebra": 0., "predictions": 0.}
        total_rows = total_contexts = 0
        for cohort in ("development", "confirmation"):
            feature_file = HERE / dataset / f"{cohort}_features.json"
            features = read(feature_file)["cases"]
            outcomes = read(HERE / dataset / f"{cohort}_outcomes.json")
            assert outcomes["features_sha256"] == sha256_file(feature_file)
            if cohort == "confirmation":
                assert outcomes["created_at"] > locked["created_at"]
            for case, feat, actual in zip(plan["cohorts"][cohort], features, outcomes["cases"]):
                target = case["probe"]["target"]["event_id"]
                assert target == feat["target_event_id"] == actual["target_event_id"]
                assert not set(case["panel"]) & set(case["context_masks"])
                roots = set(e for row in case["root_ids"] for e in row) - {0}
                assert case["context_masks"] == sorted(roots, key=lambda e: priority(dataset, target, "context", e))[:3]
                assert [r["event_id"] for r in feat["rows"]] == case["panel"]
                assert [r["event_id"] for r in actual["rows"]] == case["panel"]
                for name, error in feat["errors"].items():
                    maximum[name] = max(maximum.get(name, 0.), error)
                for f, a in zip(feat["rows"], actual["rows"]):
                    p = f["physical"]
                    ep, ec, ea = p["dp"] - p["d0"], p["dc"] - p["d0"], p["da"] - p["d0"]
                    budget = abs(ep) + abs(ec)
                    release = (max(0., max(abs(ep), abs(ec)) - abs(ea)) / max(budget, 1e-12)) if ep * ec < 0 else 0.
                    assert abs(release - f["features"]["release_fraction"]) < 1e-12
                    assert abs(p["da"] - (feat["logit"] - f["masked_logit"])) < 1e-12
                    assert f["focal_name"] == min(f["paths"], key=lambda r: (-r["delta_norm"], r["group"], r["row"]))["name"]
                    recomputed = []
                    for c in a["contexts"]:
                        assert c["masked_context_event"] != f["event_id"]
                        delta = abs((c["context_logit"] - c["both_masked_logit"]) - p["da"])
                        maximum["raw_algebra"] = max(maximum["raw_algebra"], abs(delta - c["abs_change"]))
                        recomputed.append(delta)
                        total_contexts += 1
                    assert abs(float(np.mean(recomputed)) - a["y"]) < 1e-12
                    total_rows += 1
        held = flatten(dataset, "confirmation")
        bundles = joblib.load(HERE / dataset / "models.joblib")
        predictions = read(HERE / dataset / "predictions.json")["predictions"]
        for name, bundle in bundles.items():
            maximum["predictions"] = max(maximum["predictions"], float(np.max(abs(predict(bundle, held) - predictions[name]))))
        assert maximum["predictions"] < 1e-12
        # Replay fixed initial confirmation queries without using outcome-based selection.
        _, data, frozen = _load(dataset)
        held_features = read(HERE / dataset / "confirmation_features.json")["cases"]
        held_outcomes = read(HERE / dataset / "confirmation_outcomes.json")["cases"]
        for index in range(2):
            case = plan["cohorts"]["confirmation"][index]
            f = features_case(frozen, data.events, case)
            a = outcomes_case(frozen, case, f)
            assert f == held_features[index], "Independent feature replay differs"
            assert a == held_outcomes[index], "Independent outcome replay differs"
        smoke = read(HERE / dataset / "smoke.json")
        dev_features = read(HERE / dataset / "development_features.json")["cases"]
        dev_outcomes = read(HERE / dataset / "development_outcomes.json")["cases"]
        for i in range(2):
            assert smoke[i] == {"features": dev_features[i], "outcomes": dev_outcomes[i]}
        # Independently recompute the cluster bootstrap using multinomial counts.
        rows = flatten(dataset, "confirmation", True)
        y = np.array([r["y"] for r in rows])
        comparisons = summarize(dataset)["strength_minus_augmented_mse"]
        for family in ("ridge", "trees"):
            base, aug = (np.array(predictions[f"{family}_{g}"]) for g in ("strength", "augmented"))
            values = cluster_means(rows, (base-y)**2 - (aug-y)**2)
            ids = np.random.default_rng(SEED).integers(0, len(values), (10000, len(values)))
            counts = np.array([np.bincount(v, minlength=len(values)) for v in ids])
            ci = np.quantile(counts @ values / len(values), [.025, .975])
            assert np.allclose(ci, comparisons[family]["ci95"], rtol=0, atol=1e-12)
        record["datasets"][dataset] = {"status": "PASS", "maximum_errors": maximum,
            "rows_audited": total_rows, "context_pairs_audited": total_contexts,
            "native_confirmation_queries_replayed": 2, "smoke_exact_repeat": True}
    record["status"] = "PASS"
    save(HERE / "audit.json", record)


def report():
    check_lock()
    audit_record = read(HERE / "audit.json")
    assert audit_record["status"] == "PASS"
    result = {"created_at": stamp(), "datasets": {d: summarize(d) for d in DATASETS}}
    result["replicated_gate"] = all(v["gate"] for v in result["datasets"].values())
    save(HERE / "analysis.json", result)
    text = ["# Cancellation context diagnostic v1", "",
        f"Predeclared replicated diagnostic-value gate: **{'PASS' if result['replicated_gate'] else 'NOT MET'}**.",
        "", "Frozen two-layer TGAT, K=10, original unretimed histories. Three preselected",
        "one-event context masks per query; masks filter after recent-K, no backfill.",
        "Endpoint: mean absolute change in an event's logit deletion effect.",
        "This is model influence sensitivity, not prediction error, fidelity or label-preserving robustness.",
        "", "40 previously examined targets for development and 60 new targets for confirmation per dataset.",
        "All targets, source and diagnostic predictions locked before confirmation outcomes.",
        "No hyperparameter tuning, target replacement, new TGAT training or SOTA claim.", "",
        "| Dataset | Eligible queries / pairs | Predictor | Strength MSE | + Cancellation MSE | Reduction % | Paired MSE improvement 95% CI |",
        "|---|---:|---|---:|---:|---:|---|"]
    for dataset, summary in result["datasets"].items():
        for family in ("ridge", "trees"):
            c = summary["strength_minus_augmented_mse"][family]
            a, b = (summary["scores"][f"{family}_{g}"]["mse"] for g in ("strength", "augmented"))
            text.append(f"| {dataset} | {summary['eligible_queries']} / {summary['event_query_pairs']} | {family} | {a:.6f} | {b:.6f} | {c['relative_mse_reduction_percent']:.2f} | [{c['ci95'][0]:.6f}, {c['ci95'][1]:.6f}] |")
    text += ["", "Positive-direction check uses held-out residual association after development-fitted strength controls.", ""]
    for dataset, summary in result["datasets"].items():
        r = summary["positive_direction"]
        text.append(f"- {dataset}: residual product mean {r['mean']:.6f}, 95% CI {r['ci95']}; dataset gate {summary['gate']}.")
    text += ["", "All predictor scores (including simple and constant controls):", "",
             "| Dataset | Predictor | Query-weighted MSE | Query-weighted MAE |",
             "|---|---|---:|---:|"]
    for dataset, summary in result["datasets"].items():
        for name, score in summary["scores"].items():
            text.append(f"| {dataset} | {name} | {score['mse']:.6f} | {score['mae']:.6f} |")
    text += ["", "## Integrity and limits", "",
        "- Independent audit PASS: hashes, query/context exclusions, baseline-only features, fixed perturbations, raw endpoint algebra, predictions, bootstrap, smoke repeats and native replay.",
        "- The unit of resampling is a query. Histories and endpoints can overlap; confidence intervals do not establish graph-independent or new-model generalization.",
        "- Eligibility requires repeated physical history routes. This is conditional on a boundary-eligible, context-diverse sampling frame, not all historical events.",
        "- Physical route interventions may be off-manifold. Their statistics are predictors; this experiment does not establish cancellation causes instability.",
        "- The release feature is derived from finite interventions. Gains, if any, are incremental predictive utility relative to specified controls/models, not a fundamentally new source of information.",
        "- Protocol fixed both predictor families, both datasets and positive direction; one favorable mean cannot replace the predeclared gate.",
        "- Read PROTOCOL.md, source_lock.json, prediction_lock.json, audit.json, analysis.json and per-dataset raw files for reproduction.", ""]
    with (HERE / "REPORT.md").open("x") as handle:
        handle.write("\n".join(text))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "audit", "report"])
    args = parser.parse_args()
    {"fit": fit, "audit": audit, "report": report}[args.stage]()
