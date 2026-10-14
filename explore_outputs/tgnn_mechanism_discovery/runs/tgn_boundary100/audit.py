"""Independent arithmetic and overlap audit of the frozen boundary run."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "explore_outputs/tgnn_mechanism_discovery"
result = json.loads((BASE / "results/tgn_boundary100.json").read_text())
smoke = json.loads((BASE / "results/tgn_boundary_smoke3.json").read_text())
tgat = json.loads((BASE / "results/wikipedia_full_panel100_fixed_window.json").read_text())
tgat_full = json.loads((BASE / "results/wikipedia_full_panel100.json").read_text())
selected = result["selection_manifest"]["selected"]
assert result["provenance"]["fingerprint"] == smoke["provenance"]["fingerprint"]
assert result["baseline_anchor"]["cache_hit"]
assert len(result["cases"]) == len(selected) == 100
assert len({case["probe"]["target"]["event_id"] for case in result["cases"]}) == 100
assert len({case["probe"]["context_node"] for case in result["cases"]}) == 100

audit = {"case_count": 100, "readouts": {}}
for name in ("full_panel", "nonboundary", "strictly_retained", "unchanged_retained"):
    values, raw_excess, panel_sizes, minimum_norms = [], [], [], []
    for case, selection in zip(result["cases"], selected):
        probe = case["probe"]
        assert probe["target"]["event_id"] == selection["target_event_id"]
        for key in ("context_node", "root_side", "retimed_event_id", "displaced_event_id"):
            assert probe[key] == selection[key]
        readout = case["readouts"][name]
        keys = [str(key) for key in readout["event_ids"]]
        panel_sizes.append(len(keys))
        if name != "full_panel":
            assert str(probe["retimed_event_id"]) not in keys
            assert str(probe["displaced_event_id"]) not in keys
        vectors = {condition: np.array([effects[key] for key in keys])
                   for condition, effects in case["effects"].items()}
        norms = {condition: np.abs(vector).sum() for condition, vector in vectors.items()}
        minimum_norms.append(min(norms["crossing_outside"], norms["crossing_inside"]))
        distances, raw = [], []
        for contrast, left, right in (
            ("crossing", "crossing_outside", "crossing_inside"),
            ("outside_control", "outside_control", "crossing_outside"),
            ("inside_control", "crossing_inside", "inside_control"),
        ):
            l1 = float(np.abs(vectors[left] - vectors[right]).sum())
            nl1 = l1 / max(float(norms[left] + norms[right]), 1e-12)
            assert abs(nl1 - readout["comparisons"][contrast]["normalized_l1"]) < 1e-12
            distances.append(nl1)
            raw.append(l1)
        excess = distances[0] - max(distances[1:])
        assert abs(excess - readout["dependency_excess"]) < 1e-12
        values.append(excess)
        raw_excess.append(raw[0] - max(raw[1:]))
    values = np.array(values)
    rng = np.random.default_rng(result["seed"])
    interval = np.quantile(np.median(rng.choice(values, size=(10000, 100)), axis=1), [0.025, 0.975])
    np.testing.assert_allclose(interval, result["summary"][name]["dependency_excess"]["median_bootstrap_95_interval"], atol=1e-12)
    audit["readouts"][name] = {
        "median_excess": float(np.median(values)),
        "bootstrap_95_interval": interval.tolist(),
        "positive_count": int(np.count_nonzero(values > 0)),
        "zero_count": int(np.count_nonzero(values == 0)),
        "negative_count": int(np.count_nonzero(values < 0)),
        "at_least_0_1_count": int(np.count_nonzero(values >= 0.1)),
        "median_raw_l1_excess": float(np.median(raw_excess)),
        "positive_raw_l1_excess_count": int(np.count_nonzero(np.array(raw_excess) > 0)),
        "positive_nl1_but_nonpositive_raw_count": int(np.count_nonzero((values > 0) & (np.array(raw_excess) <= 0))),
        "median_panel_size": float(np.median(panel_sizes)),
        "minimum_panel_size": min(panel_sizes),
        "minimum_crossing_profile_norm": float(min(minimum_norms)),
        "both_crossing_norms_at_least_1e_3_count": int(np.count_nonzero(np.array(minimum_norms) >= 1e-3)),
    }

full_by_target = {case["probe"]["target"]["event_id"]: case for case in result["cases"]}
for case in smoke["cases"]:
    repeated = full_by_target[case["probe"]["target"]["event_id"]]
    for key in ("conditions", "effects", "readouts"):
        assert case[key] == repeated[key], (case["selection_rank"], key)
audit["smoke_repeat_exact_case_count"] = len(smoke["cases"])
primary = audit["readouts"]["nonboundary"]
signal = primary["bootstrap_95_interval"][0] > 0 and primary["positive_count"] >= 60
audit["primary_gate"] = {
    "readout": "nonboundary", "signal_pass": signal,
    "median_at_least_0_1": primary["median_excess"] >= 0.10,
    "passed": signal and primary["median_excess"] >= 0.10,
}
assert audit["primary_gate"] == result["summary"]["primary_gate"]
audit["maximum_identity_error"] = max(value for case in result["cases"] for value in case["identity_errors"].values())
assert audit["maximum_identity_error"] <= 1e-6
audit["actual_trace_verified_condition_count"] = sum(case["actual_trace_verified_conditions"] for case in result["cases"])
audit["mask_context_checks"] = sum(case["mask_context_checks"] for case in result["cases"])
for filename, expected in result["provenance"]["file_sha256"].items():
    assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected, filename
archive = Path(result["provenance"]["source_archive"])
assert hashlib.sha256(archive.read_bytes()).hexdigest() == result["provenance"]["source_archive_sha256"]
audit["source_and_input_hashes_verified"] = True
paired = {row["target_event_id"]: row["fixed_window_nonboundary_excess"] for row in tgat["case_rows"]}
assert set(paired) == set(full_by_target)
audit["tgat_matched_nonboundary"] = {
    "case_count": len(paired), "median_excess": float(np.median(list(paired.values()))),
    "positive_count": sum(value > 0 for value in paired.values()),
}
tgat_panels = {case["probe"]["target"]["event_id"]: set(case["dependency_profile"]["event_ids"])
               for case in tgat_full["cases"]}
audit["tgat_identical_full_event_panel_count"] = sum(
    set(case["readouts"]["full_panel"]["event_ids"]) == tgat_panels[target]
    for target, case in full_by_target.items()
)
audit["input_sha256"] = {
    filename: hashlib.sha256((BASE / "results" / filename).read_bytes()).hexdigest()
    for filename in ("tgn_boundary100.json", "tgn_boundary_smoke3.json",
                     "wikipedia_full_panel100_fixed_window.json", "wikipedia_full_panel100.json")
}
audit["audit_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
audit["execution_sha256"] = {
    filename: hashlib.sha256((Path(__file__).parent / filename).read_bytes()).hexdigest()
    for filename in ("command.sh", "environment.txt")
}
destination = BASE / "results/tgn_boundary100_audit.json"
destination.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print(json.dumps(audit, indent=2, sort_keys=True))
