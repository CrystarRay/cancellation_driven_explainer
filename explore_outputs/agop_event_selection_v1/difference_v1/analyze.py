"""Analyze the locked AGOP-difference development test without tuning it."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare import SEED, check_lock, sha256_file, vertices, write_json


def main(output):
    out = Path(output)
    _, source = check_lock(out)
    result = json.loads((out / "results.json").read_text())
    audit = json.loads((out / "audit.json").read_text())
    if not audit["passed"] or audit["results_sha256"] != sha256_file(out / "results.json"):
        raise RuntimeError("Native replay is missing or stale")
    parent = json.loads((source / "results.json").read_text())
    old_by_id = {c["event_id"]: c for c in parent["cases"]}
    bits = vertices(8)
    flat = []
    for case in result["cases"]:
        for mask, matrix in case["matrices"].items():
            matrix = np.array(matrix)
            absent = bits[int(mask)] == 0
            np.testing.assert_allclose(matrix[absent], 0, atol=1e-12)
            np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
        for trace_name in ("greedy_trace", "diagonal_trace"):
            previous = 255
            for step in case[trace_name]:
                minimum = min((row["matrix_distance"], row["mask"]) for row in step["proposals"])
                if step["chosen_mask"] != minimum[1]:
                    raise RuntimeError("Greedy choice does not minimize the recorded score")
                current = step["chosen_mask"]
                if current & previous != current or int(bits[current].sum()) != int(bits[previous].sum())-1:
                    raise RuntimeError("Greedy sequence does not remove exactly one retained event")
                previous = current
        old_case = old_by_id[case["event_id"]]
        for row in case["selections"]:
            if not np.isclose(row["abs_logit_error"], abs(row["logit"]-case["full_logit"]), atol=1e-12, rtol=0):
                raise RuntimeError("Reported logit error arithmetic is incorrect")
        for row in [*old_case["selections"], *case["selections"]]:
            flat.append({"event_id": case["event_id"], "method": row["method"], "k": row["k"],
                         **{key: row[key] for key in ("abs_logit_error", "abs_probability_error_pp", "decision_agreement")}})
    with (out / "per_query.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    methods = ["random", "recent", "gradient_abs", "gradient_joint", "agop_diag", "agop_full",
               "agop_rank2", "delta_single_rank", "delta_diagonal_greedy", "delta_greedy"]
    summary = []
    for method in methods:
        for k in (2, 4, 6):
            rows = [row for row in flat if row["method"] == method and row["k"] == k]
            if len(rows) != 20:
                raise RuntimeError("Missing paired target results")
            summary.append({"method": method, "k": k,
                            **{key: float(np.mean([row[key] for row in rows])) for key in
                               ("abs_logit_error", "abs_probability_error_pp", "decision_agreement")}})
    rng = np.random.default_rng(SEED)
    resamples = rng.integers(0, 20, (5000, 20))
    comparisons = {}
    for control in ("gradient_joint", "agop_full", "delta_diagonal_greedy"):
        difference = []
        for case in result["cases"]:
            selected = [r for r in flat if r["event_id"] == case["event_id"] and r["k"] == 4]
            errors = {r["method"]: r["abs_logit_error"] for r in selected}
            difference.append(errors[control]-errors["delta_greedy"])
        difference = np.array(difference)
        comparisons[control] = {"mean_logit_error_reduction": float(difference.mean()),
                                "paired_bootstrap95": np.quantile(difference[resamples].mean(axis=1), [.025, .975]).tolist(),
                                "query_wins_ties_losses": [int((difference > 1e-9).sum()),
                                                          int((np.abs(difference) <= 1e-9).sum()),
                                                          int((difference < -1e-9).sum())]}
    signal = all(comparisons[key]["mean_logit_error_reduction"] > 0 and comparisons[key]["paired_bootstrap95"][0] > 0
                 for key in ("gradient_joint", "agop_full"))
    budget = {"cached_parent_native_forwards": 5120, "new_selection_native_forwards": 0,
              "estimated_matrices": sum(c["matrix_count"] for c in result["cases"]),
              "exact_expectation_gradients": sum(c["expectation_gradients"] for c in result["cases"]),
              "selection_and_estimation_seconds": result["seconds"],
              "native_audit_forwards": audit["native_forward_calls"]}
    analysis = {"development_only": True, "case_count": 20, "summary": summary,
                "k4_primary_comparisons": comparisons, "fresh_target_signal": signal,
                "budget": budget, "audit": audit}
    write_json(out / "analysis.json", analysis)
    lines = ["# Difference-of-AGOP event selection: development result", "",
             f"**Fresh-target signal criterion: {'met' if signal else 'not met'}.** This is a new selector evaluated on the already-inspected 20-query Wikipedia/TGAT development panel.", "",
             "The selector preserves the original full-history gate AGOP: at each step it removes the event minimizing the Frobenius distance between the original matrix and the candidate retained-history matrix. The reference remains fixed across steps.", "",
             "For retained indicator s, F_s(m)=F(s*m), g_s=s*grad F(s*m), and M_s=mean(g_s*g_s^T), with the same 16 contexts and 8 aligned coordinates. Removed coordinates have zero derivatives. F is the stochastic-history expected logit, not unsmoothed TGAT autograd.", "",
             "## Native prediction error", "", "Mean absolute deviation from the full-history logit; lower is better.", "",
             "| Method | Keep 2/8 | Keep 4/8 | Keep 6/8 |", "|---|---:|---:|---:|"]
    for method in methods:
        values = [next(r for r in summary if r["method"] == method and r["k"] == k)["abs_logit_error"] for k in (2, 4, 6)]
        lines.append(f"| {method} | " + " | ".join(f"{v:.5f}" for v in values) + " |")
    lines += ["", "`delta_single_rank` retains events with largest leave-one-out matrix changes. `delta_diagonal_greedy` repeats the greedy search using only diagonal changes. `delta_greedy` is the fixed primary candidate. Existing baseline selections remain unchanged.", "",
              "## Primary development comparisons", "", "At k=4, positive values mean delta_greedy reduced prediction error; intervals resample queries."]
    for control, row in comparisons.items():
        low, high = row["paired_bootstrap95"]
        lines += ["", f"- Versus {control}: reduction {row['mean_logit_error_reduction']:.5f}, paired 95% interval [{low:.5f}, {high:.5f}], wins/ties/losses {row['query_wins_ties_losses']}."]
    lines += ["", "| k=4 method | Probability error / percentage points | Decision agreement |", "|---|---:|---:|"]
    for row in summary:
        if row["k"] == 4:
            lines.append(f"| {row['method']} | {row['abs_probability_error_pp']:.5f} | {100*row['decision_agreement']:.2f}% |")
    lines += ["", "## Cost and verification", "",
              f"Reused {budget['cached_parent_native_forwards']} native predictions; selection added no native forwards. Estimated {budget['estimated_matrices']} matrices with {budget['exact_expectation_gradients']} expectation-gradient evaluations in {result['seconds']:.2f} seconds.",
              f"Separately reloaded native TGAT and replayed {audit['native_forward_calls']} distinct per-query selected/boundary sets. Maximum replay difference: {audit['max_logit_error']:.3g} logit. This is an implementation audit by the same agent.",
              "Analytic checks cover aligned masked linear gradients, nonlinear chain-rule removal, irrelevant events, indefinite differences, and a fixed full-matrix greedy reference. Saved greedy traces are checked for minimal scores and exactly one removal per step.", "",
              "## Interpretation boundary", "",
              "A difference between two AGOP matrices measures a change in squared sensitivity geometry. It can be indefinite; it is not an AGOP, an event's intrinsic matrix, or a nonlinear interaction estimator. Matching matrices does not ensure matching outputs.",
              "This test compresses 8 selected root events while retaining other history. The same complete native-output table estimates all matrices and supplies evaluation values: this is a transductive exact-estimator experiment, with no runtime or blind-test claim.",
              "The original outputs were inspected before this idea was implemented. The new protocol was locked before its selection run; its bootstrap intervals are descriptive development evidence. No best candidate was substituted into the primary rule after outcomes.",
              "The result does not trigger automatic tuning or fresh-target measurement. Candidate matrices, greedy proposals, event sets, native outputs, code/parent hashes and replay records are retained."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"fresh_target_signal": signal, "comparisons": comparisons, "budget": budget}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    main(parser.parse_args().output)
