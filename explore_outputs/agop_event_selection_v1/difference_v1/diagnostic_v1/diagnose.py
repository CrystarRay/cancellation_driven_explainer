"""Cached descriptive diagnostic; no new selector or native-model calls."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DIFF = HERE.parent
BASE = DIFF.parent
sys.path.insert(0, str(DIFF))
from compare import check_lock, distance, masked_agop, vertices, sha256_file, write_json, SEED
from experiment import expectation_gradient


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts)-counts
    return (starts+(counts-1)/2)[inverse]


def spearman(x, y):
    x, y = ranks(x), ranks(y)
    x, y = x-x.mean(), y-y.mean()
    denominator = np.linalg.norm(x)*np.linalg.norm(y)
    return float(x @ y / denominator) if denominator else None


def row_fraction(before, after, event):
    squared = float(((before-after)**2).sum())
    if not squared:
        return None
    forced = float(2*(before[event]**2).sum()-before[event, event]**2)
    fraction = forced/squared
    if not -1e-10 <= fraction <= 1+1e-10:
        raise RuntimeError("Matrix-difference decomposition failed")
    return float(np.clip(fraction, 0, 1))


def toy_cases():
    contexts = np.random.default_rng(SEED).uniform(.1, .9, (16, 4))
    definitions = {
        "positive_linear": (4, lambda b: 4*b[:, 0]+2*b[:, 1]+b[:, 2]),
        "opposing_linear": (3, lambda b: 4*b[:, 0]-4*b[:, 1]+b[:, 2]),
        "context_dependent": (3, lambda b: 10*b[:, 0]*(1-b[:, 1])+b[:, 2]),
        "negated_context_dependent": (3, lambda b: -10*b[:, 0]*(1-b[:, 1])-b[:, 2]),
    }
    result = {}
    for name, (n, function) in definitions.items():
        bits = vertices(n)
        values = function(bits)
        reference = masked_agop(values, contexts[:, :n], np.ones(n))
        scores = [distance(reference, masked_agop(values, contexts[:, :n], 1-np.eye(n)[i])) for i in range(n)]
        effects = [float(values[-1]-values[(2**n-1) ^ (1 << i)]) for i in range(n)]
        top = int(np.argmax(scores))
        one = np.flatnonzero(bits.sum(axis=1) == 1)
        oracle = int(one[np.argmin(np.abs(values[one]-values[-1]))])
        result[name] = {"scores": scores, "signed_effects": effects,
                        "absolute_effects": np.abs(effects).tolist(),
                        "agop": reference.tolist(), "top_event": top,
                        "top_event_only_output_error": float(abs(values[1 << top]-values[-1])),
                        "best_single_event_mask": oracle,
                        "best_single_event_output_error": float(abs(values[oracle]-values[-1]))}
    assert result["positive_linear"]["scores"][-1] == 0
    assert result["positive_linear"]["absolute_effects"] == [4., 2., 1., 0.]
    assert result["opposing_linear"]["best_single_event_output_error"] == 0
    assert result["opposing_linear"]["top_event_only_output_error"] > 0
    context = result["context_dependent"]
    assert context["absolute_effects"] == [0., 10., 1.]
    assert context["scores"][0] > context["scores"][2]
    np.testing.assert_allclose(context["scores"], result["negated_context_dependent"]["scores"], atol=1e-12)
    np.testing.assert_allclose(context["signed_effects"], -np.array(result["negated_context_dependent"]["signed_effects"]))
    return result


def prepare(source, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    source = Path(source).resolve()
    _, parent = check_lock(source)
    audit = json.loads((source / "audit.json").read_text())
    if not audit["passed"] or audit["results_sha256"] != sha256_file(source / "results.json"):
        raise RuntimeError("Difference-selector audit is absent or stale")
    lock = {"source": str(source), "parent": str(parent),
            "source_hashes": {str(p): sha256_file(p) for p in
                              (source / "plan.json", source / "results.json", source / "audit.json",
                               parent / "raw_tables.json", BASE / "experiment.py", DIFF / "compare.py")},
            "script_sha256": sha256_file(__file__),
            "protocol_sha256": sha256_file(HERE / "PROTOCOL.md"), "development_only": True}
    write_json(out / "plan.json", lock)
    print(json.dumps({"locked": str(out / "plan.json")}))


def mean_defined(values):
    defined = [v for v in values if v is not None]
    return float(np.mean(defined)) if defined else None


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    out = Path(output)
    lock = json.loads((out / "plan.json").read_text())
    for path, digest in lock["source_hashes"].items():
        if sha256_file(path) != digest:
            raise RuntimeError(f"Locked source changed: {path}")
    if sha256_file(__file__) != lock["script_sha256"] or sha256_file(HERE / "PROTOCOL.md") != lock["protocol_sha256"]:
        raise RuntimeError("Diagnostic code/protocol changed after lock")
    if (out / "analysis.json").exists():
        raise FileExistsError("Preserve the existing diagnostic")
    start = time.perf_counter()
    raw = json.loads((Path(lock["parent"]) / "raw_tables.json").read_text())
    diff_result = json.loads((Path(lock["source"]) / "results.json").read_text())
    bits = vertices(8)
    events, states, queries, greedy_rows, matrix_counts = [], [], [], [], []
    for old in diff_result["cases"]:
        event_id = old["event_id"]
        table = raw[str(event_id)]
        values = np.array(table["logits"])
        contexts = np.array(table["contexts"])[:16]
        matrices = {}
        def matrix(mask):
            if mask not in matrices:
                matrices[mask] = masked_agop(values, contexts, bits[mask])
            return matrices[mask]
        np.testing.assert_allclose(matrix(255), table["matrix"], atol=1e-12, rtol=0)
        for k in (8, 6, 4):
            for mask in np.flatnonzero(bits.sum(axis=1) == k):
                mask = int(mask)
                retained = np.flatnonzero(bits[mask])
                before = matrix(mask)
                scores, effects, rms, fractions = [], [], [], []
                for i in retained:
                    reduced = mask ^ (1 << int(i))
                    after = matrix(reduced)
                    score = distance(before, after)
                    effect = float(abs(values[mask]-values[reduced]))
                    sensitivity = float(np.sqrt(max(before[i, i], 0)))
                    fraction = row_fraction(before, after, i)
                    scores.append(score); effects.append(effect); rms.append(sensitivity); fractions.append(fraction)
                    events.append({"event_id": event_id, "state_mask": mask, "retained_count": k,
                                   "coordinate": int(i), "reduced_mask": reduced,
                                   "agop_change_score": score, "rms_gradient_score": sensitivity,
                                   "signed_removal_effect": float(values[mask]-values[reduced]),
                                   "abs_removal_effect": effect, "forced_row_fraction": fraction})
                if mask == 255:
                    np.testing.assert_allclose(scores, old["single_event_scores"], atol=1e-12, rtol=0)
                # For the multilinear extension this is an algebraic identity,
                # not a predictive baseline fitted from separate observations.
                boundary = expectation_gradient(values, bits[mask][None, :])[0]*bits[mask]
                np.testing.assert_allclose(np.abs(boundary[retained]), effects, atol=1e-12, rtol=0)
                states.append({"event_id": event_id, "state_mask": mask, "retained_count": k,
                               "delta_spearman": spearman(scores, effects), "rms_spearman": spearman(rms, effects),
                               "delta_removal_regret": float(effects[int(np.argmin(scores))]-min(effects)),
                               "rms_removal_regret": float(effects[int(np.argmin(rms))]-min(effects)),
                               "forced_row_fraction": mean_defined(fractions),
                               "zero_matrix_differences": sum(v is None for v in fractions)})
        for step in old["greedy_trace"]:
            scores = [p["matrix_distance"] for p in step["proposals"]]
            errors = [float(abs(values[p["mask"]]-values[-1])) for p in step["proposals"]]
            chosen = step["chosen_mask"]
            chosen_error = float(abs(values[chosen]-values[-1]))
            greedy_rows.append({"event_id": event_id, "retained_count": step["retained_count"],
                                "chosen_mask": chosen, "proposal_count": len(scores),
                                "score_error_spearman": spearman(scores, errors),
                                "chosen_error": chosen_error, "best_proposal_error": min(errors),
                                "one_step_regret": chosen_error-min(errors),
                                "chosen_is_best_proposal": bool(chosen_error <= min(errors)+1e-9)})
        for k in (8, 6, 4):
            rows = [s for s in states if s["event_id"] == event_id and s["retained_count"] == k]
            query = {"event_id": event_id, "retained_count": k, "states": len(rows)}
            for metric in ("delta_spearman", "rms_spearman", "delta_removal_regret", "rms_removal_regret", "forced_row_fraction"):
                query[metric] = mean_defined([s[metric] for s in rows])
            query["undefined_delta_correlations"] = sum(s["delta_spearman"] is None for s in rows)
            query["undefined_rms_correlations"] = sum(s["rms_spearman"] is None for s in rows)
            queries.append(query)
        if len(matrices) > 219:
            raise RuntimeError("Matrix estimation budget exceeded")
        matrix_counts.append(len(matrices))
    write_csv(out / "event_ledger.csv", events)
    write_csv(out / "state_ledger.csv", states)
    write_csv(out / "query_ledger.csv", queries)
    write_csv(out / "greedy_steps.csv", greedy_rows)
    toys = toy_cases()
    write_json(out / "controlled_examples.json", toys)
    rng = np.random.default_rng(SEED)
    summaries = []
    for k in (8, 6, 4):
        rows = [q for q in queries if q["retained_count"] == k]
        summary = {"retained_count": k, "queries": len(rows), "states": sum(q["states"] for q in rows)}
        for metric in ("delta_spearman", "rms_spearman", "delta_removal_regret", "rms_removal_regret", "forced_row_fraction"):
            numbers = np.array([q[metric] for q in rows if q[metric] is not None])
            sample = rng.integers(0, len(numbers), (5000, len(numbers)))
            summary[metric] = {"mean": float(numbers.mean()),
                               "bootstrap95": np.quantile(numbers[sample].mean(axis=1), [.025, .975]).tolist(),
                               "defined_queries": len(numbers)}
        paired = np.array([q["delta_spearman"]-q["rms_spearman"] for q in rows
                           if q["delta_spearman"] is not None and q["rms_spearman"] is not None])
        sample = rng.integers(0, len(paired), (5000, len(paired)))
        summary["delta_minus_rms_spearman"] = {"mean": float(paired.mean()),
                "bootstrap95": np.quantile(paired[sample].mean(axis=1), [.025, .975]).tolist()}
        summaries.append(summary)
    per_query_greedy = []
    for event_id in raw:
        rows = [g for g in greedy_rows if g["event_id"] == int(event_id)]
        per_query_greedy.append({"event_id": int(event_id),
                                "mean_spearman": mean_defined([g["score_error_spearman"] for g in rows]),
                                "mean_one_step_regret": float(np.mean([g["one_step_regret"] for g in rows]))})
    greedy_summary = {"steps": len(greedy_rows),
                      "mean_query_spearman": mean_defined([g["mean_spearman"] for g in per_query_greedy]),
                      "mean_one_step_regret": float(np.mean([g["mean_one_step_regret"] for g in per_query_greedy])),
                      "chosen_is_best_steps": sum(g["chosen_is_best_proposal"] for g in greedy_rows),
                      "undefined_step_correlations": sum(g["score_error_spearman"] is None for g in greedy_rows),
                      "per_query": per_query_greedy}
    analysis = {"development_only": True, "native_calls": 0, "queries": len(raw),
                "estimated_matrices": sum(matrix_counts),
                "expectation_gradients_for_matrices": 16*sum(matrix_counts),
                "binary_boundary_gradient_checks": len(states),
                "event_state_observations": len(events), "state_summaries": summaries,
                "greedy_summary": greedy_summary,
                "undefined_delta_correlations": sum(s["delta_spearman"] is None for s in states),
                "undefined_rms_correlations": sum(s["rms_spearman"] is None for s in states),
                "zero_matrix_differences": sum(s["zero_matrix_differences"] for s in states),
                "seconds": time.perf_counter()-start, "plan_sha256": sha256_file(out / "plan.json")}
    write_json(out / "analysis.json", analysis)
    report(out, analysis, queries, toys)
    print(json.dumps({"summaries": summaries, "greedy_summary": {k:v for k,v in greedy_summary.items() if k != 'per_query'}}))


def report(out, analysis, queries, toys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, metric, label, color in ((-.08, "delta_spearman", "AGOP change", "#4C72B0"),
                                         (.08, "rms_spearman", "Contextual RMS gradient", "#DD8452")):
        for position, k in enumerate((8, 6, 4)):
            values = [q[metric] for q in queries if q["retained_count"] == k and q[metric] is not None]
            ax.scatter(np.full(len(values), position+offset), values, color=color, alpha=.45, s=20)
            ax.plot(position+offset, np.mean(values), "_", color=color, markersize=18, markeredgewidth=3,
                    label=label if position == 0 else None)
    ax.set(xticks=[0, 1, 2], xticklabels=["8 (full panel)", "6", "4"],
           xlabel="Retained events before removal", ylabel="Within-state Spearman (averaged within query)", ylim=(-1.05, 1.05))
    ax.axhline(0, color="gray", linewidth=.8)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "diagnostic.png", dpi=180)
    fig.savefig(out / "diagnostic.pdf")
    plt.close(fig)
    lines = ["# Does AGOP change predict native event-removal effects?", "",
             "Cached descriptive diagnostic: 20 already-inspected Wikipedia/TGAT queries, 8-event panels, unchanged background. No training or new native predictions.", "",
             "For each retained state S, rank events by ||M_S-M_(S-i)||_F and compare against |f(S)-f(S-i)|. Correlations are computed within states, averaged within queries, then bootstrapped by query.", "",
             "| Retained events | States | AGOP-change Spearman [95% interval] | RMS-gradient Spearman | Paired difference [95% interval] |", "|---|---:|---:|---:|---:|"]
    for s in analysis["state_summaries"]:
        d, r, p = s["delta_spearman"], s["rms_spearman"], s["delta_minus_rms_spearman"]
        lines.append(f"| {s['retained_count']} | {s['states']} | {d['mean']:.3f} [{d['bootstrap95'][0]:.3f}, {d['bootstrap95'][1]:.3f}] | {r['mean']:.3f} | {p['mean']:.3f} [{p['bootstrap95'][0]:.3f}, {p['bootstrap95'][1]:.3f}] |")
    lines += ["", "![Per-query correlations](diagnostic.png)", "",
              "| Retained events | Regret: remove smallest AGOP-change | Regret: remove smallest RMS gradient | Forced-row fraction of squared AGOP change |", "|---|---:|---:|---:|"]
    for s in analysis["state_summaries"]:
        lines.append(f"| {s['retained_count']} | {s['delta_removal_regret']['mean']:.4f} | {s['rms_removal_regret']['mean']:.4f} | {100*s['forced_row_fraction']['mean']:.1f}% |")
    greedy = analysis["greedy_summary"]
    lines += ["", "Regret compares a one-event removal against the best actual removal in the same state. The forced-row fraction measures how much matrix change follows directly from zeroing the removed coordinate; the remainder is changes in retained coordinates.", "",
              "## Recorded greedy-objective choices", "",
              f"Across {greedy['steps']} steps, full-reference matrix-distance scores had mean query-averaged correlation {greedy['mean_query_spearman']:.3f} with candidate total prediction errors. The chosen removal was best among its available proposals in {greedy['chosen_is_best_steps']}/{greedy['steps']} steps. Mean one-step regret was {greedy['mean_one_step_regret']:.4f} logit.", "",
              "This is a direct check of proposal ranking by the existing objective, not a new oracle-assisted selector. Local event-change scores above and full-reference greedy scores here have different reference matrices and different target effects.", "",
              "## Controlled examples", "",
              "Positive linear f=4b0+2b1+b2 has correctly ordered scores and a zero-score irrelevant coordinate.",
              f"For opposing linear f=4b0-4b1+b2, retaining the highest matrix-change event alone gives error {toys['opposing_linear']['top_event_only_output_error']:.1f}; retaining b2 gives error 0. Accurate single-event rankings need not produce good subsets.",
              f"For f=10b0(1-b1)+b2 at the all-present history, removing b0 changes the output by 0 but has score {toys['context_dependent']['scores'][0]:.3f}; removing b2 changes it by 1 but has score {toys['context_dependent']['scores'][2]:.3f}. Averaging sensitivities over other histories can reverse the local importance ranking.",
              "Negating the function preserves all AGOPs and scores while reversing signed removal effects. This demonstrates sign blindness only; the absolute effects stay unchanged.", "",
              "## Scope and audit", "",
              f"Analyzed {analysis['event_state_observations']} event-state observations. Undefined correlations: AGOP change {analysis['undefined_delta_correlations']}, RMS gradient {analysis['undefined_rms_correlations']}; zero matrix changes {analysis['zero_matrix_differences']}. Undefined correlations were excluded with per-query counts retained.",
              f"Computed {analysis['estimated_matrices']} aligned matrices, {analysis['expectation_gradients_for_matrices']} expectation gradients for their estimation, and {analysis['binary_boundary_gradient_checks']} extra boundary-gradient consistency checks; zero new native predictions.",
              "Parent hashes and passing native audits are verified. Recomputed full matrices and original event scores agree with previous artifacts. Binary-boundary gradients equal native leave-one-out effects as an algebraic consistency check, not as an independent prediction baseline. Raw ledgers, toy outputs, source lock, PNG and PDF are retained.",
              "Bootstrap intervals describe these reused development queries. They do not establish cross-model or independent-target generalization or uniquely identify a cause of selector failure. No score tuning or new selector was performed."]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default=str(DIFF / "runs/development20"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.output)
    else:
        run(args.output)
