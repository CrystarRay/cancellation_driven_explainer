"""Summarize direct-autograd event rankings under a locked common evaluator."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run import SEED, locked, sha256_file, write_json, spearman


def main(output):
    out = Path(output); plan = locked(out)
    evaluation = json.loads((out / "evaluation.json").read_text())
    scored = json.loads((out / "scores.json").read_text())
    audit = json.loads((out / "audit.json").read_text())
    if not audit["passed"] or audit["evaluation_sha256"] != sha256_file(out / "evaluation.json"):
        raise RuntimeError("Passing native audit is absent or stale")
    if evaluation["scores_sha256"] != sha256_file(out / "scores.json"):
        raise RuntimeError("Scores changed after evaluation")
    methods = ["random", "recent", "attention_sum", "gradient", "mean_gradient", "integrated_gradients", "agop_diagonal", "agop_rank2"]
    # Recompute singleton alignment and each curve from raw predictions.
    flat = []
    for case, source in zip(evaluation["cases"], scored["cases"], strict=True):
        assert case["event_id"] == source["event_id"]
        effects = np.abs(case["single_signed_effects"])
        for metric in case["metrics"]:
            correlations = [spearman(s, effects) for s in source["scores"][metric["method"]]]
            defined = [c for c in correlations if c is not None]
            expected = float(np.mean(defined)) if defined else None
            if expected is not None and abs(expected-metric["spearman"]) > 1e-12:
                raise RuntimeError("Rank-correlation arithmetic mismatch")
            row = {"event_id": case["event_id"], "candidate_count": len(case["events"]),
                   "method": metric["method"], "spearman": metric["spearman"]}
            for curve in metric["curves"]:
                values = [abs(case["full_logit"]-s["logit"]) for s in curve["selections"]]
                np.testing.assert_allclose(values, [s["absolute_change"] for s in curve["selections"]], atol=1e-12, rtol=0)
                if abs(np.mean(values)-curve["mean_absolute_change"]) > 1e-12:
                    raise RuntimeError("Joint-change arithmetic mismatch")
                row[f"remove_{int(100*curve['fraction'])}pct"] = curve["mean_absolute_change"]
            flat.append(row)
    with (out / "per_query.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    rng = np.random.default_rng(SEED)
    summary = []
    for method in methods:
        rows = [r for r in flat if r["method"] == method]
        values = np.array([r["spearman"] for r in rows if r["spearman"] is not None])
        if not len(values):
            raise RuntimeError(f"No defined query correlations: {method}")
        sample = rng.integers(0, len(values), (5000, len(values)))
        summary.append({"method": method, "mean_spearman": float(values.mean()),
                        "bootstrap95": np.quantile(values[sample].mean(axis=1), [.025, .975]).tolist(),
                        "undefined_queries": len(rows)-len(values),
                        **{key: float(np.mean([r[key] for r in rows])) for key in ("remove_10pct", "remove_25pct", "remove_50pct")}})
    comparisons = {}
    for control in ("gradient", "mean_gradient", "agop_diagonal", "integrated_gradients"):
        differences = []
        for case in evaluation["cases"]:
            values = {m["method"]: m["spearman"] for m in case["metrics"]}
            if values[control] is not None and values["agop_rank2"] is not None:
                differences.append(values["agop_rank2"]-values[control])
        differences = np.array(differences)
        sample = rng.integers(0, len(differences), (5000, len(differences)))
        comparisons[control] = {"mean_spearman_gain": float(differences.mean()),
                                "paired_bootstrap95": np.quantile(differences[sample].mean(axis=1), [.025, .975]).tolist(),
                                "paired_queries": len(differences)}
    signal = all(comparisons[c]["mean_spearman_gain"] > 0 and comparisons[c]["paired_bootstrap95"][0] > 0
                 for c in ("gradient", "agop_diagonal"))
    ig_errors = np.array([abs(c["ig_completeness_error"]) for c in scored["cases"]])
    ig_relative = [abs(c["ig_completeness_error"])/max(abs(c["full_logit"]-c["ig_zero_logit"]), 1e-12) for c in scored["cases"]]
    budget = {"queries": len(scored["cases"]), "mean_candidate_count": float(np.mean([len(c["events"]) for c in scored["cases"]])),
              "gated_forward_calls": sum(c["gated_forwards"] for c in scored["cases"]),
              "backward_calls": sum(c["backwards"] for c in scored["cases"]),
              "native_scoring_baseline_forwards": len(scored["cases"]),
              "native_evaluation_calls": evaluation["native_calls"], "native_audit_calls": audit["native_forward_calls"],
              "scoring_seconds": scored["seconds"], "evaluation_seconds": evaluation["seconds"],
              "gradient_seconds": sum(c["timings"]["gradient"] for c in scored["cases"]),
              "shared_agop_mean_seconds": sum(c["timings"]["shared_agop_and_mean"] for c in scored["cases"]),
              "integrated_gradients_seconds": sum(c["timings"]["integrated_gradients"] for c in scored["cases"])}
    analysis = {"summary": summary, "primary_comparisons": comparisons, "development_signal": signal,
                "budget": budget, "audit": audit, "max_all_one_error": max(c["all_one_error"] for c in scored["cases"]),
                "finite_difference_checks_passed": sum(x["passed"] for c in scored["cases"] for x in c["finite_difference_checks"]),
                "coarse_fd_checks_requiring_refinement": sum(bool(x["refinements"]) for c in scored["cases"] for x in c["finite_difference_checks"]),
                "ig_mean_abs_completeness_error": float(ig_errors.mean()),
                "ig_max_abs_completeness_error": float(ig_errors.max()),
                "ig_median_relative_completeness_error": float(np.median(ig_relative))}
    write_json(out / "analysis.json", analysis)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    means = np.array([r["mean_spearman"] for r in summary])
    errors = np.array([[r["mean_spearman"]-r["bootstrap95"][0], r["bootstrap95"][1]-r["mean_spearman"]] for r in summary]).T
    axes[0].barh(methods, means, xerr=errors, color=["#4C72B0" if m.startswith("agop") else "#999999" for m in methods], capsize=3)
    axes[0].set(xlabel="Mean within-query Spearman", title="Alignment with native singleton effects")
    axes[0].axvline(0, color="black", linewidth=.7)
    for row in summary:
        axes[1].plot([10, 25, 50], [row[f"remove_{p}pct"] for p in (10, 25, 50)], marker="o", label=row["method"])
    axes[1].set(xlabel="Top-ranked events removed (%)", ylabel="Mean absolute native logit change", title="Common native structural-removal evaluator")
    axes[1].legend(fontsize=8)
    fig.suptitle("Direct TGAT attribution: 20 development queries")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=180)
    fig.savefig(out / "comparison.pdf")
    plt.close(fig)
    lines = ["# Direct TGAT event-importance comparison", "",
             f"**Primary AGOP development signal: {'met' if signal else 'not met'}.** Frozen Wikipedia/TGAT, 20 previously inspected queries, all sampled historical events (mean {budget['mean_candidate_count']:.1f}/query). This is a pilot against simple attribution baselines, not a comparison with official temporal explainers.", "",
             "Gradients come directly from native TGAT with event-ID gates multiplying node/edge/time message tokens at every sampled occurrence. All-one gates preserve the original computation. Zero-amplitude messages are not native event deletion. Earlier multilinear cache scores are not used.", "",
             "## Common native evaluation", "",
             "Primary: within-query Spearman correlation with absolute native single-event removal effects. Secondary columns: absolute native logit change after removing the highest-ranked fraction, larger indicating stronger joint influence. Removal uses the same recent-K/filter/no-backfill evaluator for every method. No prediction-flip objective or class filtering.", "",
             "| Method | Mean Spearman [95% interval] | Remove 10% | Remove 25% | Remove 50% |", "|---|---:|---:|---:|---:|"]
    for s in summary:
        lines.append(f"| {s['method']} | {s['mean_spearman']:.3f} [{s['bootstrap95'][0]:.3f}, {s['bootstrap95'][1]:.3f}] | {s['remove_10pct']:.4f} | {s['remove_25pct']:.4f} | {s['remove_50pct']:.4f} |")
    lines += ["", "![Direct attribution comparison](comparison.png)", "",
              "Random averages 32 rankings, never chooses the best. Attention averages heads and sums all layer/occurrence weights. The diagonal AGOP score is exactly average squared gradient; rank-2 is the fixed activity score from the top two eigenpairs. Both use the same 16 near-one gate contexts. Mean gradient is a matched context-averaging control.", "",
              "## Fixed primary comparisons", "", "Positive differences favor agop_rank2; uncertainty resamples queries."]
    for control, c in comparisons.items():
        low, high = c["paired_bootstrap95"]
        lines += ["", f"- Versus {control}: mean Spearman gain {c['mean_spearman_gain']:.4f}, paired 95% interval [{low:.4f}, {high:.4f}]."]
    lines += ["", "## Implementation and numerical checks", "",
              f"All-one identity maximum error: {analysis['max_all_one_error']:.3g}; {analysis['finite_difference_checks_passed']}/40 directional derivative checks passed. Independent occurrence traces matched, finder/hooks were restored, and original model/data hashes were verified.",
              f"{analysis['coarse_fd_checks_requiring_refinement']} coarse derivative checks required agreement at BOTH smaller finite-difference steps under the unchanged tolerance. The original partial run and step-size investigation are preserved; the engineering refinement preceded native-removal evaluation and changed no method scores.",
              f"A separately loaded model replayed all {audit['native_forward_calls']} distinct evaluated histories, maximum difference {audit['max_logit_error']:.3g} logit. This is an implementation audit by the same agent.",
              f"Integrated Gradients used 64 midpoint steps from zero-message amplitude to the original graph. Absolute completeness residual: mean {ig_errors.mean():.5f}, max {ig_errors.max():.5f} logit; median relative residual {100*np.median(ig_relative):.2f}%. This finite integration approximation and nonempty-graph baseline must be considered when interpreting its scores.", "",
              "## Cost", "",
              f"Scoring: {budget['gated_forward_calls']} gated forwards and {budget['backward_calls']} backwards, plus {budget['native_scoring_baseline_forwards']} native baseline/attention forwards, in {budget['scoring_seconds']:.2f} seconds. Native evaluation: {budget['native_evaluation_calls']} forwards in {budget['evaluation_seconds']:.2f} seconds. Replay adds {budget['native_audit_calls']} forwards.",
              f"Measured totals: ordinary gradient {budget['gradient_seconds']:.2f}s; shared AGOP/mean-context estimation and eigenscore {budget['shared_agop_mean_seconds']:.2f}s; IG {budget['integrated_gradients_seconds']:.2f}s. Sampling/attention preparation and common evaluation are reported separately. Budgets differ; no equal-runtime or efficiency-superiority claim.", "",
              "## Limits", "",
              "This is a factual unsigned event-salience comparison. It does not return supporting-only evidence or an optimized counterfactual. Absolute joint effects can cancel and need not track single-event rank correlation. Structural deletion differs from continuous message suppression; the common native evaluator exposes that gap.",
              "The same 20 development targets were inspected in previous projects, but scores were saved before measuring this pilot's full-candidate native removal outcomes. No independent target generalization, planted-rule recovery or SOTA/novelty claim. TempME, TGNNExplainer and temporal Shapley have not been integrated or run here.",
              "Scores, signed gradients, contexts, AGOPs, actual native outcomes, per-query metrics and audit records are preserved. No method versions were retuned after outcomes."]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"development_signal": signal, "primary_comparisons": comparisons, "budget": budget,
                      "ig_mean_abs_completeness_error": float(ig_errors.mean())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--output", required=True)
    main(parser.parse_args().output)
