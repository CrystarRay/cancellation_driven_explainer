"""Independent arithmetic/selection/provenance checks, no model execution."""
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "explore_outputs/tgnn_mechanism_discovery"
RESULTS = BASE / "results"
SEED = 20261014


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(name):
    return json.loads((RESULTS / name).read_text())


def close(actual, expected, atol=1e-12):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=atol)


def correlation(x, y):
    a, b = rankdata(x), rankdata(y)
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def contrasts(case, panel):
    pairings = [("outside_control", "outside_control", "crossing_outside"),
                ("crossing", "crossing_outside", "crossing_inside"),
                ("inside_control", "crossing_inside", "inside_control")]
    distances, raw = {}, {}
    for name, left, right in pairings:
        a = np.asarray([case["effects"][left][str(key)] for key in panel])
        b = np.asarray([case["effects"][right][str(key)] for key in panel])
        raw[name] = float(np.abs(a - b).sum())
        distances[name] = raw[name] / max(float(np.abs(a).sum() + np.abs(b).sum()), 1e-12)
    return {"nl1": distances, "raw_l1": raw,
            "excess": distances["crossing"] - max(distances["outside_control"], distances["inside_control"]),
            "raw_l1_excess": raw["crossing"] - max(raw["outside_control"], raw["inside_control"])}


lock_path = RESULTS / "tgat_history_prediction_lock.json"
lock = read(lock_path.name)
analysis = read("tgat_history_prediction_analysis.json")
assert analysis["prediction_lock_sha256"] == digest(lock_path)
assert lock["protocol_sha256"] == digest(BASE / "PREREG_TGAT_HISTORY_PREDICTION.md")
wiki_train = read("wikipedia_history_prediction_features.json")["development"]
models = {}
for name, cols in (("nonhistory", ["edge", "time", "departing_attention"]),
                   ("with_history", ["edge", "time", "departing_attention", "history"])):
    x = np.log1p([[row["features"][col] for col in cols] for row in wiki_train])
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.0
    z = (x - center) / scale
    y = np.asarray([row["outcome"] for row in wiki_train])
    beta = np.linalg.solve(z.T @ z + np.eye(len(cols)), z.T @ (y - y.mean()))
    stored = lock["models"][name]
    assert stored["columns"] == cols and stored["alpha"] == 1.0
    for expected, actual in ((center, stored["mean"]), (scale, stored["scale"]),
                             (beta, stored["coefficients"]), (y.mean(), stored["intercept"])):
        close(actual, expected)
    models[name] = (cols, center, scale, beta, y.mean())
close(lock["constant_prediction"], np.median(y))

audit = {"audit_script_sha256": digest(__file__), "prediction_lock_sha256": digest(lock_path),
         "datasets": {}}
for dataset in ("wikipedia", "reddit"):
    features_path = RESULTS / f"{dataset}_history_prediction_features.json"
    features = read(features_path.name)
    assert digest(features_path) == lock["feature_input_hashes"][dataset]
    for path, expected in features["provenance"].items():
        assert digest(ROOT / path) == expected, path
    archive_checked = 0
    with tarfile.open(str(features_path) + ".sources.tar.gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                assert hashlib.sha256(archive.extractfile(member).read()).hexdigest() == features["provenance"][member.name]
                archive_checked += 1
    selection = read(f"{dataset}_history_prediction_selection.json")
    assert selection["selected"] == [row["probe"] for row in features["holdout"]]
    assert len(selection["selected"]) == 100
    contexts = [row["context_node"] for row in selection["selected"]]
    targets = [row["target"]["event_id"] for row in selection["selected"]]
    assert len(set(contexts)) == len(set(targets)) == 100
    assert not set(contexts) & set(selection["excluded_contexts"])
    assert not set(targets) & set(selection["excluded_targets"])
    prior_probe_artifacts = 0
    for path in RESULTS.glob("*.json"):
        if "history_prediction" in path.name:
            continue
        if not (path.name.startswith(dataset + "_")
                or (dataset == "wikipedia" and path.name == "sampling_cliff_smoke.json")):
            continue
        previous = json.loads(path.read_text()).get("cases", [])
        if not isinstance(previous, list):
            continue
        prior_probe_artifacts += 1
        for row in previous:
            probe = row.get("probe", {})
            target = probe.get("target", {}).get("event_id", row.get("target_event_id"))
            assert target not in targets, path
            assert probe.get("context_node") not in contexts, path
    for path, expected in selection["exclusion_manifest_hashes"].items():
        assert digest(ROOT / path) == expected
        for row in json.loads((ROOT / path).read_text())["selected"]:
            assert row["context_node"] not in contexts and row["target_event_id"] not in targets

    max_identity = 0
    for row in features["development"] + features["holdout"]:
        info = row["feature_audit"]
        scale = max(sum(info["reference_slot_norms"]), 1e-12)
        vectors = {key: np.asarray(value) for key, value in info["weighted_component_deltas"].items()}
        for key, value in vectors.items():
            close(row["features"][key], np.linalg.norm(value) / scale)
        close(row["features"]["full"], np.linalg.norm(sum(vectors.values())) / scale)
        close(row["features"]["departing_attention"], np.mean(info["departing_attention_per_head"]))
        assert info["incoming_cutoff"] == row["probe"]["crossing_outside_time"]
        max_identity = max(max_identity, row["native_identity_error"])
    assert max_identity <= 1e-7
    predictions = lock["datasets"][dataset]["cases"]
    low_cut, high_cut = np.quantile([row["features"]["history"] for row in features["development"]], [1/3, 2/3])
    close(lock["datasets"][dataset]["group_cutoffs"], [low_cut, high_cut])
    assert len(predictions) == len(features["holdout"]) == 100
    for row, predicted in zip(features["holdout"], predictions):
        assert row["features"] == predicted["features"]
        assert row["probe"]["target"]["event_id"] == predicted["target_event_id"]
        expected_group = "low" if row["features"]["history"] < low_cut else (
            "high" if row["features"]["history"] > high_cut else "middle")
        assert predicted["group"] == expected_group
        for name, (cols, center, scale, beta, intercept) in models.items():
            x = np.log1p([row["features"][col] for col in cols])
            close(predicted["predictions"][name], ((x - center) / scale) @ beta + intercept)
        close(predicted["predictions"]["constant"], lock["constant_prediction"])
    actual_path = RESULTS / f"{dataset}_history_prediction_holdout100.json"
    actual = read(actual_path.name)
    assert actual["prediction_lock_sha256"] == digest(lock_path)
    smoke_path = RESULTS / f"{dataset}_history_prediction_smoke2.json"
    smoke = read(smoke_path.name)
    assert smoke["cases"] == actual["cases"][:2]
    assert features_path.stat().st_mtime_ns < lock_path.stat().st_mtime_ns < smoke_path.stat().st_mtime_ns
    assert smoke_path.stat().st_mtime_ns < actual_path.stat().st_mtime_ns
    assert len(actual["cases"]) == 100
    assert [row["target_event_id"] for row in actual["cases"]] == targets
    for row, expected_features in zip(actual["cases"], features["holdout"]):
        probe = row["probe"]
        boundary = {probe["retimed_event_id"], probe["displaced_event_id"]}
        fields = {name: set(value) for name, value in row["receptive_field_event_ids"].items()}
        assert row["panel_event_ids"] == sorted(set.union(*fields.values()) - boundary)
        retained = sorted((fields["crossing_outside"] & fields["crossing_inside"]) - boundary)
        assert row["intersection_retained_event_ids"] == retained
        for profile in row["effects"].values():
            assert set(profile) == {str(key) for key in row["panel_event_ids"]}
        for key, panel in (("outcome", row["panel_event_ids"]), ("intersection_retained", retained)):
            expected = contrasts(row, panel)
            for metric in ("excess", "raw_l1_excess"):
                close(row[key][metric], expected[metric])
            for metric in ("nl1", "raw_l1"):
                for contrast, value in expected[metric].items():
                    close(row[key][metric][contrast], value)
        close(row["baselines"]["crossing_outside"], expected_features["outside_logit"])
        assert len(set(row["retiming_steps"])) == 1
        samples = row["root_sample_event_ids"]
        assert samples["outside_control"] == samples["crossing_outside"]
        assert samples["inside_control"] == samples["crossing_inside"]
        side = 0 if probe["root_side"] == "source" else 1
        inside, outside = samples["crossing_inside"], samples["crossing_outside"]
        assert inside[1-side] == outside[1-side]
        assert set(inside[side]) - set(outside[side]) == {probe["retimed_event_id"]}
        assert set(outside[side]) - set(inside[side]) == {probe["displaced_event_id"]}
    y = np.asarray([row["outcome"]["excess"] for row in actual["cases"]])
    summary = analysis["datasets"][dataset]
    x = np.asarray([row["features"]["history"] for row in predictions])
    for name in predictions[0]["features"]:
        close(summary["correlations"][name]["rho"], correlation(
            [row["features"][name] for row in predictions], y))
    rng = np.random.default_rng(SEED)
    boot = [correlation(x[indices], y[indices]) for indices in rng.integers(0, 100, (10000, 100))]
    boot = [value for value in boot if value is not None]
    close(summary["correlations"]["history"]["bootstrap_95_interval"], np.quantile(boot, [.025, .975]))
    lo = y[[row["group"] == "low" for row in predictions]]
    hi = y[[row["group"] == "high" for row in predictions]]
    assert len(lo) == summary["history_groups"]["low_count"]
    assert len(hi) == summary["history_groups"]["high_count"]
    rng = np.random.default_rng(SEED)
    differences = np.median(rng.choice(hi, (10000, len(hi))), axis=1) - np.median(
        rng.choice(lo, (10000, len(lo))), axis=1)
    close(summary["history_groups"]["difference"], np.median(hi) - np.median(lo))
    close(summary["history_groups"]["bootstrap_95_interval"], np.quantile(differences, [.025, .975]))
    errors = {}
    for name in ("nonhistory", "with_history", "constant"):
        errors[name] = np.abs(y - [row["predictions"][name] for row in predictions])
        close(summary["mae"][name], errors[name].mean())
    differences = errors["nonhistory"] - errors["with_history"]
    rng = np.random.default_rng(SEED)
    boot = rng.choice(differences, (10000, 100)).mean(1)
    close(summary["mae_improvement_with_history"]["mean"], differences.mean())
    close(summary["mae_improvement_with_history"]["bootstrap_95_interval"], np.quantile(boot, [.025, .975]))
    gate = (summary["correlations"]["history"]["rho"] >= .30
            and summary["correlations"]["history"]["bootstrap_95_interval"][0] > 0
            and summary["history_groups"]["bootstrap_95_interval"][0] > 0)
    assert gate == summary["gate_passed"]
    audit["datasets"][dataset] = {"new_context_count": 100, "context_and_target_overlap": 0,
        "feature_rows_checked": 200, "outcomes_checked": 100,
        "prior_case_artifacts_checked_for_overlap": prior_probe_artifacts,
        "archived_sources_checked": archive_checked, "maximum_native_identity_error": max_identity,
        "smoke_exact_repeat": True, "lock_before_smoke_before_full": True,
        "primary_rho": summary["correlations"]["history"], "gate_passed": gate,
        "panel_size_range": [min(len(row["panel_event_ids"]) for row in actual["cases"]),
                             max(len(row["panel_event_ids"]) for row in actual["cases"])]}
assert analysis["replicated_predictive_candidate"] == all(row["gate_passed"] for row in audit["datasets"].values())
audit["status"] = "PASS"
output = json.dumps(audit, indent=2, sort_keys=True)
(RESULTS / "tgat_history_prediction_audit.json").write_text(output + "\n")
(Path(__file__).parent / "audit_output.json").write_text(output + "\n")
print(output)
