"""Fresh replay, paired comparisons and failed-candidate reporting."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qiea_native"))
from common import inputs, load, sha256, verify_copy, write_json
from experiment import verify_lock


def paired(left, right):
    delta = np.asarray(left)-np.asarray(right)
    rng = np.random.default_rng(20261018)
    boot = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1)
    return {"mean_difference_pp": float(delta.mean()), "bootstrap95": np.quantile(boot, [.025, .975]).tolist(),
            "wins": int(np.sum(delta > 1e-4)), "ties": int(np.sum(np.abs(delta) <= 1e-4)),
            "losses": int(np.sum(delta < -1e-4))}


def main():
    root = Path(sys.argv[1]).resolve()
    locked = verify_lock(root)
    verify_copy()
    torch.set_num_threads(1)
    _, _, model, _, checkpoint = load()
    assert sha256(checkpoint) == locked["checkpoint_sha256"]
    analysis = {"audit_status": "PASS", "cohorts": {}, "fresh_replays": 0, "max_probability_error": 0.0}
    for cohort in ("development", "validation"):
        plan_path = root / f"{cohort}_plan.json"
        plan = json.loads(plan_path.read_text())
        run = json.loads((root / cohort / "manifest.json").read_text())
        assert run["status"] == "COMPLETE" and len(run["results"]) == 10
        assert run["plan_sha256"] == sha256(plan_path)
        assert run["lock_sha256"] == sha256(root / "lock.json")
        scores = {name: [] for name in ("mechanism_greedy", "additive_combination", "mechanism_combination", "qiea", "greedy")}
        checks, per_target = [], []
        if cohort == "validation":
            native = json.loads((root / "validation_native_baselines/manifest.json").read_text())
            assert native["status"] == "COMPLETE" and len(native["results"]) == 20
            assert native["plan_sha256"] == sha256(plan_path)
        with torch.no_grad():
            for case, row in zip(plan["cases"], run["results"]):
                j = case["row_index"]
                sf = root / cohort / f"selection_{j:02d}.json"
                assert sha256(sf) == row["selection_sha256"]
                selected = json.loads(sf.read_text())
                assert selected["identity_max_error"] < 1e-5
                assert selected["native_full_calls"] == len(case["candidates"])+1
                original = float(model.get_prob(*inputs(case["target"]))[0])
                assert abs(original-case["p_full"]) < 1e-6
                for name, result in row["methods"].items():
                    assert result["deleted"] == selected["methods"][name]["deleted"]
                    assert len(set(result["deleted"])) == len(result["deleted"]) <= case["qiea_budget"]
                    assert set(result["deleted"]).issubset(case["candidates"])
                    replay = float(model.get_prob(*inputs(case["target"]),
                                   edge_idx_preserve_list=sorted(set(case["candidates"])-set(result["deleted"])))[0])
                    err = abs(replay-result["p_deleted"])
                    assert err < 1e-6 and abs(result["fidelity_pp"]-100*(original-replay)) < 1e-4
                    analysis["fresh_replays"] += 1
                    analysis["max_probability_error"] = max(analysis["max_probability_error"], err)
                    scores[name].append(result["fidelity_pp"])
                a = selected["methods"]
                predicted_gain = a["mechanism_combination"]["predicted_directional_effect"]-a["mechanism_greedy"]["predicted_directional_effect"]
                assert predicted_gain >= -1e-10
                for method in ("qiea", "greedy"):
                    if cohort == "development":
                        baseline = json.loads((Path(locked["current_research"]) / method / f"result_{j:02d}.json").read_text())
                        matching_cap = baseline["native_budget"] == case["qiea_budget"]
                    else:
                        baseline = next(x for x in native["results"] if x["method"] == method and x["row_index"] == j)
                        matching_cap = baseline["matches_common_cap"]
                    assert baseline["event_id"] == int(case["target"][3])
                    replay = float(model.get_prob(*inputs(case["target"]),
                                   edge_idx_preserve_list=sorted(set(case["candidates"])-set(baseline["deleted"])))[0])
                    assert abs(replay-baseline["p_deleted"]) < 1e-6
                    assert abs(100*(original-replay)-baseline["fidelity_pp"]) < 1e-4
                    analysis["fresh_replays"] += 1
                    scores[method].append(baseline["fidelity_pp"])
                    checks.append({"method": method, "row_index": j, "matched_cap": matching_cap})
                per_target.append({"event_id": int(case["target"][3]), "predicted_gain_logit": predicted_gain,
                                   "true_gain_over_old_pp": scores["mechanism_combination"][-1]-scores["mechanism_greedy"][-1],
                                   "mechanism_scores": selected["mechanism_search"]["unique_scored"],
                                   "score_limit_reached": selected["mechanism_search"]["score_limit_reached"],
                                   "selection_seconds": selected["selection_seconds"]})
        analysis["cohorts"][cohort] = {
            "mean_fidelity_pp": {name: float(np.mean(values)) for name, values in scores.items()},
            "paired": {other: paired(scores["mechanism_combination"], scores[other]) for other in scores if other != "mechanism_combination"},
            "native_budget_checks": checks, "per_target": per_target,
            "score_limit_hit_count": sum(x["score_limit_reached"] for x in per_target),
            "predicted_improvement_but_true_degradation": sum(x["predicted_gain_logit"] > 1e-5 and x["true_gain_over_old_pp"] < -1e-4 for x in per_target)}
    validation = analysis["cohorts"]["validation"]["paired"]
    analysis["candidate_gates"] = {
        "search_gain_mean_positive": validation["mechanism_greedy"]["mean_difference_pp"] > 0,
        "mechanism_gain_mean_positive": validation["additive_combination"]["mean_difference_pp"] > 0,
        "both_bootstrap_lower_bounds_positive": all(validation[x]["bootstrap95"][0] > 0 for x in ("mechanism_greedy", "additive_combination"))}
    write_json(root / "analysis.json", analysis)
    lines = ["# Mechanism-guided combination search v1", "", "Candidate-only, deletion-only, no retraining or true-forward search correction.",
             "Fidelity is signed probability change in percentage points. Higher is better.", "",
             "| Method | Development10 | Disjoint validation10 |", "|---|---:|---:|"]
    for name in ("mechanism_greedy", "additive_combination", "mechanism_combination", "qiea", "greedy"):
        lines.append(f"| {name} | {analysis['cohorts']['development']['mean_fidelity_pp'][name]:.3f} | {analysis['cohorts']['validation']['mean_fidelity_pp'][name]:.3f} |")
    lines += ["", "## Validation paired differences (new mechanism search minus comparator)", ""]
    for name, stats in validation.items():
        lines.append(f"- {name}: {stats['mean_difference_pp']:+.3f}pp, query-bootstrap95% {stats['bootstrap95']}, W/T/L={stats['wins']}/{stats['ties']}/{stats['losses']}.")
    lines += ["", f"Candidate gates: {analysis['candidate_gates']}", "",
              f"Independent native replay: {analysis['fresh_replays']} explanations PASS; source/checkpoint/plan hashes PASS.",
              "Both primary controls use identical native singleton information, model, deletion cap and evaluator.",
              "Combination search uses more surrogate evaluations; it does not get additional native joint outcomes during selection.",
              "A better surrogate score is not a guarantee of better true fidelity; per-target counterexamples are retained in analysis.json.",
              "Development targets were previously inspected; validation is disjoint within this experiment, not certified temporal test data.",
              "No hyperparameter sweep or post-result method selection was performed. This ten-target validation cannot establish SOTA.",
              "Native GreeDy uses round while QIEA/Ours use floor; any cap mismatches below prevent a strict equal-budget headline.",
              str([x for x in analysis['cohorts']['validation']['native_budget_checks'] if not x['matched_cap']]), "",
              "See lock.json, source archive, PROTOCOL.md, full selection/landscape files, and analysis.json."]
    (root / "REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"audit_status": analysis["audit_status"], "candidate_gates": analysis["candidate_gates"],
                      "results": {k: v["mean_fidelity_pp"] for k, v in analysis["cohorts"].items()}}, indent=2))


if __name__ == "__main__":
    main()
