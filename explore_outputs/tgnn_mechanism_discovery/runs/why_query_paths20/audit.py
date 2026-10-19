"""Recompute diagnostics from retained signed event effects, without a model."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[4]
    results = root / "explore_outputs/tgnn_mechanism_discovery/results"
    output = {"status": "passed", "datasets": {}}
    for dataset in ("wikipedia", "reddit"):
        path = results / f"why_query_paths_{dataset}20.json"
        run = json.loads(path.read_text())
        source_path = results / f"{dataset}_full_panel100.json"
        source = json.loads(source_path.read_text())
        assert run["status"] == "completed_exploratory_diagnostic"
        assert len(run["cases"]) == 20 and run["all_identity_gates_passed"]
        assert run["hashes"]["input"] == digest(source_path)
        assert run["hashes"]["source"] == digest(root / "src/sampling_cliff/why_query_paths.py")
        assert run["hashes"]["preregistration"] == digest(
            root / "explore_outputs/tgnn_mechanism_discovery/PREREG_WHY_QUERY_PATHS.md")
        for name, expected in source["assets"].items():
            assert run["hashes"]["assets"][name.removesuffix("_sha256")] == expected
        count = 0
        for case, original in zip(run["cases"], source["cases"][:20]):
            assert case["target_event_id"] == original["probe"]["target"]["event_id"]
            boundary = {original["probe"]["retimed_event_id"], original["probe"]["displaced_event_id"]}
            assert case["panel_event_ids"] == [e for e in original["dependency_profile"]["event_ids"]
                                               if e not in boundary]
            effects = {k: np.asarray(v) for k, v in case["effects"].items()}
            assert all(len(v) == len(case["panel_event_ids"]) for v in effects.values())
            natural = effects["inside"] - effects["outside"]
            affine = effects["affine_inside"] - effects["affine_outside"]
            assert np.array_equal(natural, case["decoder"]["natural_recomposition"])
            assert np.array_equal(affine, case["decoder"]["affine_recomposition"])
            assert np.array_equal(natural - affine, case["decoder"]["nonlinear_residual"])
            assert float(abs(natural).sum()) == case["natural_raw_l1"]
            for name, metrics in case["patches"].items():
                remaining = float(abs(effects[name] - effects["outside"]).sum())
                assert remaining == metrics["raw_l1_remaining"]
                assert float(abs(natural).sum()) - remaining == metrics["raw_l1_reduction"]
            interaction = (effects["packet+query"] - effects["packet"]
                           - effects["routing+residual+merge_skip"] + effects["inside"])
            assert np.array_equal(interaction, case["packet_query_signed_interaction"])
            assert max(case["identity_errors"].values()) <= run["tolerance"]
            count += len(case["panel_event_ids"])
        for name, stats in run["summary"]["patches"].items():
            values = [c["patches"][name]["raw_l1_reduction"] for c in run["cases"]]
            assert float(np.median(values)) == stats["raw_l1_reduction"]["median"]
            assert sum(v > 0 for v in values) == stats["positive_raw_reduction_count"]
        output["datasets"][dataset] = {
            "cases": 20, "masked_event_count": count, "result_sha256": digest(path),
            "maximum_identity_error": max(max(c["identity_errors"].values()) for c in run["cases"]),
            "checks": "frozen assets/source/protocol, panel, raw effects, factorial, affine residual, summaries",
        }
    smoke = json.loads((results / "why_query_paths_wikipedia_smoke1.json").read_text())
    full = json.loads((results / "why_query_paths_wikipedia20.json").read_text())
    assert smoke["cases"][0] == full["cases"][0]
    output["smoke_exact_repeat"] = True
    destination = results / "why_query_paths20_audit.json"
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
