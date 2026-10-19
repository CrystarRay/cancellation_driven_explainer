"""Independent saved-vector, matching, selection and provenance audit."""
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "explore_outputs/tgnn_mechanism_discovery"
RESULTS = BASE / "results"
SEED = 20261014
ORG = ("original", "rebound", "joint_null")
PAIRS = {"crossing": ("crossing_outside", "crossing_inside"),
         "outside_control": ("outside_control", "crossing_outside"),
         "inside_control": ("crossing_inside", "inside_control")}


def read(name):
    return json.loads((RESULTS / name).read_text())


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


def summary(values):
    if not values:
        return {"count": 0}
    x = np.asarray(values)
    rng = np.random.default_rng(SEED)
    boot = np.median(rng.choice(x, (10000, len(x)), replace=True), axis=1)
    return {"median": float(np.median(x)),
            "median_bootstrap_95_interval": np.quantile(boot, [.025, .975]).tolist()}


def metrics(profiles, panel):
    vectors = {org: {condition: np.array([values[str(key)] for key in panel])
                     for condition, values in profiles[org].items()} for org in ORG}
    changes = {org: {name: vectors[org][right] - vectors[org][left] for name, (left, right) in PAIRS.items()}
               for org in ORG}
    result = {}
    for org in ("rebound", "joint_null"):
        interaction = {name: changes[org][name] - changes["original"][name] for name in PAIRS}
        norm = {name: np.abs(value).mean() for name, value in interaction.items()}
        result[org] = {"vectors": interaction, "mean_absolute": norm,
                       "effect": norm["crossing"] - max(norm["outside_control"], norm["inside_control"])}
    return result, vectors


lock_path = RESULTS / "tgat_organization_match_lock.json"
lock = read(lock_path.name)
analysis = read("tgat_organization_match_analysis.json")
assert lock["protocol_sha256"] == sha(BASE / "PREREG_TGAT_ORGANIZATION_MATCH.md")
audit = {"audit_script_sha256": sha(__file__), "lock_sha256": sha(lock_path), "datasets": {}}
for dataset in ("wikipedia", "reddit"):
    selection_path = RESULTS / f"{dataset}_organization_match_selection.json"
    selection = read(selection_path.name)
    assert lock["datasets"][dataset]["selection_sha256"] == sha(selection_path)
    for path, digest in selection["provenance"].items():
        assert sha(ROOT / path) == digest, path
    archived_count = 0
    with tarfile.open(str(selection_path) + ".sources.tar.gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                assert hashlib.sha256(archive.extractfile(member).read()).hexdigest() == selection["provenance"][member.name]
                archived_count += 1
    prior = read(f"{dataset}_history_prediction_selection.json")
    assert [row["probe"] for row in selection["cases"]] == prior["selected"]
    assert len(selection["cases"]) == 100
    eligible = [row for row in selection["cases"] if row["eligible"]]
    ids = [row["probe"]["target"]["event_id"] for row in eligible]
    assert len(eligible) == selection["eligible_count"]
    assert ids == lock["datasets"][dataset]["eligible_targets"]
    maximum_caliper = 0
    chosen_directions = []
    for row in eligible:
        valid = [candidate for candidate in row["candidates"] if candidate["admissible"]]
        chosen = max(valid, key=lambda value: (value["direction_change"], -value["index"]))
        assert chosen["index"] == row["chosen_index"]
        assert chosen["permutation"] == row["permutation"]
        assert len(row["panel_event_ids"]) >= 3
        assert not set(row["panel_event_ids"]) & set(row["excluded_lower_event_ids"])
        assert row["batch_identity_error"] <= 1e-5
        assert row["selected_reapplication_error"] <= 1e-5
        for condition, match in row["matching"].items():
            for name, values in match["original_gap_vectors"].items():
                original = np.asarray(values)
                changed = np.asarray(match["rebound_gap_vectors"][name])
                error = abs(np.linalg.norm(changed) / max(np.linalg.norm(original), 1e-12) - 1)
                close(match["relative_norm_errors"][name], error)
                assert error <= .02
                maximum_caliper = max(maximum_caliper, error)
            a = np.asarray(match["original_gap_vectors"]["weighted_value"])
            b = np.asarray(match["rebound_gap_vectors"]["weighted_value"])
            close(match["relative_weighted_vector_change"], np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12))
            close(match["direction_change"], np.linalg.norm(a / np.linalg.norm(a) - b / np.linalg.norm(b)))
        assert row["matching"]["crossing_inside"]["relative_weighted_vector_change"] >= .05 - 1e-6
        chosen_directions.append(row["matching"]["crossing_inside"]["direction_change"])
    full_path = RESULTS / f"{dataset}_organization_match_full.json"
    full = read(full_path.name)
    smoke_path = RESULTS / f"{dataset}_organization_match_smoke2.json"
    smoke = read(smoke_path.name)
    assert full["lock_sha256"] == smoke["lock_sha256"] == sha(lock_path)
    assert [row["target_event_id"] for row in full["cases"]] == ids
    assert smoke["cases"] == full["cases"][:2]
    assert selection_path.stat().st_mtime_ns < lock_path.stat().st_mtime_ns < smoke_path.stat().st_mtime_ns
    assert smoke_path.stat().st_mtime_ns < full_path.stat().st_mtime_ns
    values = {name: [] for name in ("full", "frozen")}
    residual_norms = []
    residual_controls = {name: [] for name in PAIRS}
    residual_excesses = []
    for selected, case in zip(eligible, full["cases"]):
        assert case["panel_event_ids"] == selected["panel_event_ids"]
        assert case["permutation"] == selected["permutation"]
        panel = case["panel_event_ids"]
        for mode in ("full", "frozen"):
            computed, vectors = metrics(case[f"{mode}_effects"], panel)
            for org, conditions in vectors.items():
                distances = {}
                for name, (left, right) in PAIRS.items():
                    a, b = conditions[left], conditions[right]
                    distance = np.abs(a - b).sum() / max(np.abs(a).sum() + np.abs(b).sum(), 1e-12)
                    distances[name] = float(distance)
                    close(case[f"{mode}_metrics"]["organizations"][org]["nl1"][name], distance)
                close(case[f"{mode}_metrics"]["organizations"][org]["nl1_excess"],
                      distances["crossing"] - max(distances["outside_control"], distances["inside_control"]))
            for org, record in computed.items():
                stored = case[f"{mode}_metrics"]["interactions"][org]
                close(stored["effect"], record["effect"])
                for name in PAIRS:
                    close(stored["vectors"][name], record["vectors"][name])
                    close(stored["mean_absolute"][name], record["mean_absolute"][name])
                    close(stored["signed_means"][name], record["vectors"][name].mean())
            values[mode].append(float(computed["rebound"]["effect"]))
        for name in PAIRS:
            a = np.array(case["full_metrics"]["interactions"]["rebound"]["vectors"][name])
            b = np.array(case["frozen_metrics"]["interactions"]["rebound"]["vectors"][name])
            close(case["residual_interaction_vectors"][name], a - b)
        residual_norms.append(float(np.abs(case["residual_interaction_vectors"]["crossing"]).mean()))
        norms = {name: float(np.abs(case["residual_interaction_vectors"][name]).mean()) for name in PAIRS}
        for name, value in norms.items():
            residual_controls[name].append(value)
        residual_excesses.append(norms["crossing"] - max(norms["outside_control"], norms["inside_control"]))
        for name, error in case["maximum_errors"].items():
            assert error <= (1e-6 if name in ("native_identity", "frozen_baseline") else 1e-5)
        for org, baselines in case["baselines"].items():
            for condition, baseline in baselines.items():
                assert abs(baseline["full"] - baseline["frozen"]) <= 1e-6
        samples = case["sampler"]
        assert samples["outside_control"]["root_ids"] == samples["crossing_outside"]["root_ids"]
        assert samples["inside_control"]["root_ids"] == samples["crossing_inside"]["root_ids"]
        boundary = {case["probe"]["retimed_event_id"], case["probe"]["displaced_event_id"]}
        lower = set().union(*(set(value["lower_ids"]) for value in samples.values())) - {0}
        roots = {name: set(np.asarray(value["root_ids"]).ravel()) for name, value in samples.items()}
        expected_panel = sorted((roots["crossing_outside"] & roots["crossing_inside"]) - boundary - lower - {0})
        assert panel == expected_panel
    record = analysis["datasets"][dataset]
    assert record["case_count"] == len(eligible)
    assert record["source_sha256"] == sha(full_path)
    differences = [a - b for a, b in zip(values["full"], values["frozen"])]
    for name, data in {**values, "full_minus_frozen": differences}.items():
        expected = summary(data)
        for key, value in expected.items():
            close(record[name][key], value)
    assert record["full_effect_gt_01_count"] == sum(value > .01 for value in values["full"])
    assert record["full_greater_than_frozen_count"] == sum(value > 0 for value in differences)
    org_gate = (len(eligible) >= 30 and record["full"]["median"] >= .01
                and record["full"]["median_bootstrap_95_interval"][0] > 0
                and record["full_effect_gt_01_count"] / len(eligible) >= .60)
    amp_gate = (org_gate and record["full_minus_frozen"]["median"] >= .005
               and record["full_minus_frozen"]["median_bootstrap_95_interval"][0] > 0)
    assert org_gate == record["organization_gate"]
    assert amp_gate == record["cross_layer_amplification_gate"]
    audit["datasets"][dataset] = {"screened": 100, "eligible": len(eligible),
        "archived_sources_checked": archived_count, "maximum_norm_mismatch": float(maximum_caliper),
        "median_gap_direction_change": float(np.median(chosen_directions)) if chosen_directions else None,
        "panel_size_range": [min((len(row["panel_event_ids"]) for row in eligible), default=0),
                             max((len(row["panel_event_ids"]) for row in eligible), default=0)],
        "median_residual_crossing_interaction_mean_abs": float(np.median(residual_norms)) if residual_norms else None,
        "residual_interaction_norms": {name: summary(values) for name, values in residual_controls.items()},
        "control_adjusted_residual": summary(residual_excesses),
        "organization_gate": bool(org_gate), "cross_layer_amplification_gate": bool(amp_gate),
        "smoke_exact_repeat": True, "selection_locked_before_outcomes": True}
assert analysis["replicated_organization_candidate"] == all(row["organization_gate"] for row in audit["datasets"].values())
assert analysis["replicated_amplification_candidate"] == all(row["cross_layer_amplification_gate"] for row in audit["datasets"].values())
audit["status"] = "PASS"
text = json.dumps(audit, indent=2, sort_keys=True)
(RESULTS / "tgat_organization_match_audit.json").write_text(text + "\n")
Path(__file__).with_name("audit_output.json").write_text(text + "\n")
print(text)
