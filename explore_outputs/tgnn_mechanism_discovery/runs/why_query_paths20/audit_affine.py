"""Arithmetic audit of the explicitly post-first-round affine follow-up."""
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[4]
    base = root / "explore_outputs/tgnn_mechanism_discovery"
    report = {"status": "passed", "datasets": {}}
    for dataset in ("wikipedia", "reddit"):
        path = base / f"results/why_affine_factorial_{dataset}20.json"
        run = json.loads(path.read_text())
        reference_path = base / f"results/why_query_paths_{dataset}20.json"
        reference = json.loads(reference_path.read_text())
        assert run["status"] == "completed_exploratory_followup" and len(run["cases"]) == 20
        assert hashlib.sha256(reference_path.read_bytes()).hexdigest() == run["hashes"]["reference"]
        assert hashlib.sha256((root / "src/sampling_cliff/why_affine_factorial.py").read_bytes()).hexdigest() == run["hashes"]["source"]
        assert hashlib.sha256((base / "PREREG_WHY_AFFINE_FACTORIAL.md").read_bytes()).hexdigest() == run["hashes"]["protocol"]
        above = 0
        for case, previous in zip(run["cases"], reference["cases"]):
            assert case["target_event_id"] == previous["target_event_id"]
            assert case["panel_event_ids"] == previous["panel_event_ids"]
            for mode in ("actual", "affine"):
                effects = case["effects"]
                vector = (np.array(effects[f"{mode}:packet+query"]) - effects[f"{mode}:packet"]
                          - effects[f"{mode}:routing+residual+merge_skip"] + effects[f"{mode}:inside"])
                assert np.array_equal(vector, case[f"{mode}_interaction"])
                assert float(abs(vector).sum()) == case[f"{mode}_l1"]
            assert np.array_equal(np.array(case["actual_interaction"]) - case["affine_interaction"],
                                  case["nonlinear_residual"])
            assert float(abs(np.array(case["nonlinear_residual"])).sum()) == case["residual_l1"]
            assert max(case["identity_error"], case["frozen_reference_error"]) <= 1e-5
            above += case["affine_l1"] > 1e-4
        assert run["affine_above_floor_count"] == above
        assert run["upstream_nonadditivity_gate"] == (above >= 16)
        for key, stats in run["summary"].items():
            values = np.array([c[key] for c in run["cases"] if c[key] is not None])
            samples = np.random.default_rng(reference["seed"]).choice(values, size=(10000, len(values)))
            interval = np.quantile(np.median(samples, axis=1), [0.025, 0.975])
            assert float(np.median(values)) == stats["median"]
            assert np.array_equal(interval, stats["median_bootstrap_95_interval"])
        report["datasets"][dataset] = {
            "case_count": 20, "affine_above_floor_count": int(above),
            "upstream_nonadditivity_gate": above >= 16,
            "maximum_identity_error": max(c["identity_error"] for c in run["cases"]),
            "maximum_frozen_reference_error": max(c["frozen_reference_error"] for c in run["cases"]),
            "result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (base / "results/why_affine_factorial20_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
