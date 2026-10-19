"""Recompute raw path-restoration arithmetic without using the run summarizer."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "explore_outputs/tgnn_mechanism_discovery/results"
audit = {}


def vector(values):
    return np.array([values[key] for key in sorted(values, key=int)], dtype=np.float64)


def nl1(a, b):
    return float(np.abs(a - b).sum() / max(np.abs(a).sum() + np.abs(b).sum(), 1e-12))


for dataset in ("wikipedia", "reddit"):
    path = BASE / f"{dataset}_why_paths100.json"
    result = json.loads(path.read_text())
    smoke = json.loads((BASE / f"{dataset}_why_paths_smoke3.json").read_text())
    original = json.loads((BASE / f"{dataset}_joint_patch100.json").read_text())
    assert result["case_count"] == len(result["cases"]) == 100
    assert [c["target_event_id"] for c in result["cases"]] == [c["target_event_id"] for c in original["cases"]]
    for case in smoke["cases"]:
        repeated = next(c for c in result["cases"] if c["target_event_id"] == case["target_event_id"])
        assert case == repeated
    rows = {name: [] for name in result["summary"]}
    raw_rows = {name: [] for name in result["summary"]}
    for case in result["cases"]:
        outside, inside = vector(case["outside_effects"]), vector(case["inside_effects"])
        assert case["retimed_event_id"] not in case["panel_event_ids"]
        assert case["displaced_event_id"] not in case["panel_event_ids"]
        for name, patch in case["patches"].items():
            hybrid = vector(patch["effects"])
            reduction = nl1(outside, inside) - nl1(outside, hybrid)
            assert abs(reduction - patch["dependency_distance_absolute_reduction"]) < 1e-12
            rows[name].append(reduction)
            raw_rows[name].append(float(np.abs(inside - outside).sum() - np.abs(hybrid - outside).sum()))
        for split, reference in (("candidate_key_value", "content_and_time"),
                                 ("all_root_paths", "root_query"),
                                 ("all_five_paths", "candidate_content_time_and_root_query")):
            a, b = case["patches"][split], case["patches"][reference]
            assert abs(a["patched_inside_logit"] - b["patched_inside_logit"]) <= 1e-6
            np.testing.assert_allclose(vector(a["effects"]), vector(b["effects"]), rtol=0, atol=1e-6)
        for name in ("candidate_value", "attention_residual", "merger_root_state", "root_bypasses"):
            assert case["patches"][name]["attention_distance_from_outside"] == case["original_attention_distance"]
        factorial = next(c for c in result["factorial"]["cases"]
                         if c["target_event_id"] == case["target_event_id"])
        both = vector(case["patches"]["candidate_content_time_and_root_query"]["effects"])
        root_restored = vector(case["patches"]["root_query"]["effects"])
        candidate_restored = vector(case["patches"]["content_and_time"]["effects"])
        terms = {"candidate": root_restored - both,
                 "root_state": candidate_restored - both,
                 "interaction": inside - root_restored - candidate_restored + both,
                 "residual": both - outside}
        np.testing.assert_allclose(sum(terms.values()), inside - outside, rtol=0, atol=1e-12)
        for name, values in terms.items():
            np.testing.assert_allclose(values, vector(factorial["terms"][name]["event_effects"]), rtol=0, atol=1e-12)
    summary = {}
    for name, reductions in rows.items():
        rng = np.random.default_rng(result["runtime"]["seed"])
        interval = np.quantile(np.median(rng.choice(reductions, size=(10000, 100)), axis=1), [0.025, 0.975])
        stored = result["summary"][name]
        np.testing.assert_allclose(interval, stored["nl1_distance_reduction"]["median_bootstrap_95_interval"], atol=1e-12)
        assert sum(v > 0 for v in reductions) == stored["positive_nl1_reduction_count"]
        summary[name] = {"median_nl1_reduction": float(np.median(reductions)),
                         "bootstrap_95_interval": interval.tolist(),
                         "positive_count": sum(v > 0 for v in reductions),
                         "median_raw_l1_reduction": float(np.median(raw_rows[name])),
                         "positive_raw_count": sum(v > 0 for v in raw_rows[name])}
    for filename, expected in result["file_sha256"].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected, filename
    assert hashlib.sha256(Path(str(path) + ".sources.tar.gz").read_bytes()).hexdigest() == result["source_archive_sha256"]
    maximum_reconstruction_error = max(v for c in result["cases"] for v in c["path_reconstruction_errors"].values())
    maximum_identity_error = max(max(c["identity_gates"]["trace_max_absolute_logit_error"],
                                     c["identity_gates"]["self_patch_absolute_logit_error"]) for c in result["cases"])
    assert maximum_reconstruction_error <= 1e-6
    assert maximum_identity_error <= 1e-7
    paired = {}
    for left, right in (("candidate_value", "candidate_key"),
                        ("candidate_value", "projected_query"),
                        ("root_bypasses", "projected_query")):
        difference = np.asarray(rows[left]) - np.asarray(rows[right])
        rng = np.random.default_rng(result["runtime"]["seed"])
        interval = np.quantile(np.median(rng.choice(difference, size=(10000, 100)), axis=1), [0.025, 0.975])
        paired[f"{left}_minus_{right}"] = {
            "median_paired_reduction_difference": float(np.median(difference)),
            "bootstrap_95_interval": interval.tolist(),
            "positive_count": int(np.count_nonzero(difference > 0)),
        }
    audit[dataset] = {"case_count": 100, "summary": summary,
                      "maximum_path_reconstruction_error": maximum_reconstruction_error,
                      "maximum_identity_error": maximum_identity_error,
                      "maximum_old_profile_drift": max(c["old_profile_maximum_drift"] for c in result["cases"]),
                      "smoke_repeat_exact_count": 3,
                      "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "attention_invariance_checked_case_count": 100,
                      "exploratory_paired_contrasts": paired}

audit["audit_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
destination = BASE / "tgat_why_paths_audit.json"
destination.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print(json.dumps(audit, indent=2, sort_keys=True))
