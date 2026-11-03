"""Describe query response directions; no counterfactual selection objective."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "agop_event_selection_v1"
sys.path.insert(0, str(BASE))
from experiment import SEED, sha256_file, write_json


def decomposition(gradients):
    mean = gradients.mean(axis=0)
    centered = gradients-mean
    covariance = centered.T @ centered / len(gradients)
    matrix = gradients.T @ gradients / len(gradients)
    np.testing.assert_allclose(matrix, np.outer(mean, mean)+covariance, atol=1e-12, rtol=1e-12)
    return mean, covariance, matrix


def oriented_eigenpairs(matrix, mean):
    eig, vec = np.linalg.eigh(matrix)
    order = np.argsort(-eig, kind="stable")
    eig, vec = np.maximum(eig[order], 0), vec[:, order]
    for i in range(vec.shape[1]):
        alignment = float(mean @ vec[:, i])
        if alignment < 0 or (abs(alignment) < 1e-14 and vec[np.argmax(np.abs(vec[:, i])), i] < 0):
            vec[:, i] *= -1
    return eig, vec


def captured(gradients, basis):
    energy = float((gradients**2).sum())
    if energy <= 0:
        raise ValueError("Subspace assessment requires nonzero gradient energy")
    return float(np.clip(((gradients @ basis)**2).sum()/energy, 0, 1))


def prepare(source, output):
    source, out = Path(source).resolve(), Path(output)
    out.mkdir(parents=True, exist_ok=False)
    audit = json.loads((source / "audit.json").read_text())
    if not audit["passed"] or audit["results_sha256"] != sha256_file(source / "results.json"):
        raise RuntimeError("Parent native replay audit is absent or stale")
    plan = json.loads((source / "plan.json").read_text())
    event_asset = plan["assets"]["events"]
    if sha256_file(event_asset["path"]) != event_asset["sha256"]:
        raise RuntimeError("Event metadata differs from parent asset")
    lock = {"source": str(source), "illustrated_query": plan["cases"][0]["target"]["event_id"],
            "input_hashes": {str(p): sha256_file(p) for p in
                (source / "plan.json", source / "raw_tables.json", source / "results.json",
                 source / "audit.json", Path(event_asset["path"]))},
            "script_sha256": sha256_file(__file__), "protocol_sha256": sha256_file(HERE / "PROTOCOL.md")}
    write_json(out / "plan.json", lock)
    print(json.dumps({"locked": str(out / "plan.json"), "example": lock["illustrated_query"]}))


def run(output):
    out = Path(output)
    lock = json.loads((out / "plan.json").read_text())
    for p, digest in lock["input_hashes"].items():
        if sha256_file(p) != digest:
            raise RuntimeError(f"Input changed after lock: {p}")
    if sha256_file(__file__) != lock["script_sha256"] or sha256_file(HERE / "PROTOCOL.md") != lock["protocol_sha256"]:
        raise RuntimeError("Code/protocol changed after lock")
    if (out / "profiles.json").exists():
        raise FileExistsError("Preserve the existing profiles")
    source = Path(lock["source"])
    raw = json.loads((source / "raw_tables.json").read_text())
    plan = json.loads((source / "plan.json").read_text())
    events = pd.read_csv(plan["assets"]["events"]["path"]).set_index("idx")
    profiles = []
    for case in plan["cases"]:
        event_id = case["target"]["event_id"]
        table = raw[str(event_id)]
        gradients = np.array(table["gradients"])
        train, test = gradients[:16], gradients[16:]
        mean, covariance, matrix = decomposition(train)
        np.testing.assert_allclose(matrix, table["matrix"], atol=1e-12, rtol=0)
        eig, vec = oriented_eigenpairs(matrix, mean)
        cov_eig, cov_vec = oriented_eigenpairs(covariance, mean)
        energy = float(np.trace(matrix))
        if energy <= 0:
            raise ValueError("Cached profile has no gradient energy")
        mean_norm = float(np.linalg.norm(mean))
        mean_direction = mean/mean_norm if mean_norm else np.zeros_like(mean)
        along_mean = float(mean_direction @ covariance @ mean_direction)
        profile = {"query": case["target"], "mean_gradient": mean.tolist(),
                   "agop": matrix.tolist(), "gradient_covariance": covariance.tolist(),
                   "agop_eigenvalues": eig.tolist(), "agop_directions": vec.tolist(),
                   "covariance_eigenvalues": cov_eig.tolist(), "covariance_directions": cov_vec.tolist(),
                   "mean_energy_fraction": float(mean_norm**2/energy),
                   "covariance_energy_fraction": float(np.trace(covariance)/energy),
                   "covariance_along_mean_fraction": along_mean/energy,
                   "covariance_outside_mean_fraction": float(max(np.trace(covariance)-along_mean, 0)/energy),
                   "train_top1_energy": float(eig[0]/energy),
                   "heldout_top1_energy": captured(test, vec[:, :1]),
                   "heldout_top2_energy": captured(test, vec[:, :2]),
                   "heldout_mean_direction_energy": captured(test, mean_direction[:, None]),
                   "zero_mean_direction": mean_norm == 0,
                   "events": []}
        for i, eid in enumerate(case["panel"]):
            row = events.loc[eid]
            profile["events"].append({"event_id": eid, "source": int(row["u"]), "destination": int(row["i"]),
                "timestamp": float(row["ts"]), "lag": case["target"]["timestamp"]-float(row["ts"]),
                "mean_derivative": float(mean[i]), "derivative_std": float(np.sqrt(max(covariance[i, i], 0))),
                "positive_context_fraction": float((train[:, i] > 0).mean()),
                "negative_context_fraction": float((train[:, i] < 0).mean()),
                "leading_mode_loading": float(vec[i, 0])})
        profiles.append(profile)
    write_json(out / "profiles.json", profiles)
    rng = np.random.default_rng(SEED)
    differences = np.array([p["heldout_top1_energy"]-p["heldout_mean_direction_energy"] for p in profiles])
    samples = rng.integers(0, len(profiles), (5000, len(profiles)))
    keys = ("mean_energy_fraction", "covariance_energy_fraction", "covariance_along_mean_fraction",
            "covariance_outside_mean_fraction", "train_top1_energy", "heldout_top1_energy",
            "heldout_top2_energy", "heldout_mean_direction_energy")
    summary = {key: float(np.mean([p[key] for p in profiles])) for key in keys}
    summary.update({"queries": len(profiles), "zero_mean_queries": sum(p["zero_mean_direction"] for p in profiles),
                    "top1_minus_mean_direction": float(differences.mean()),
                    "top1_minus_mean_bootstrap95": np.quantile(differences[samples].mean(axis=1), [.025, .975]).tolist(),
                    "new_native_calls": 0, "new_gradient_evaluations": 0,
                    "plan_sha256": sha256_file(out / "plan.json")})
    write_json(out / "summary.json", summary)
    example = next(p for p in profiles if p["query"]["event_id"] == lock["illustrated_query"])
    render(out, example, profiles, summary)
    print(json.dumps(summary))


def render(out, example, profiles, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    labels = [str(e["event_id"]) for e in example["events"]]
    mean = np.array(example["mean_gradient"])
    axes[0, 0].bar(np.arange(8), mean, yerr=[e["derivative_std"] for e in example["events"]],
                   color=np.where(mean >= 0, "#4C72B0", "#C44E52"), capsize=3)
    axes[0, 0].set(xticks=np.arange(8), xticklabels=labels, ylabel="Expected-logit derivative",
                   title="Signed mean response; bars show context SD")
    axes[0, 0].tick_params(axis="x", rotation=55)
    matrix = np.array(example["agop"])
    scale = float(np.abs(matrix).max())
    im = axes[0, 1].imshow(matrix/scale, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[0, 1].set(xticks=np.arange(8), yticks=np.arange(8), title="AGOP / maximum absolute entry")
    fig.colorbar(im, ax=axes[0, 1], fraction=.046)
    axes[1, 0].bar(np.arange(8), np.array(example["agop_eigenvalues"])/np.trace(matrix))
    axes[1, 0].set(xlabel="Sensitivity direction index", ylabel="Fraction of gradient energy", title="Query AGOP spectrum")
    x = np.array([p["heldout_mean_direction_energy"] for p in profiles])
    y = np.array([p["heldout_top1_energy"] for p in profiles])
    axes[1, 1].scatter(x, y, color="#4C72B0")
    low = max(0, min(x.min(), y.min())-.02)
    axes[1, 1].plot([low, 1], [low, 1], color="gray", linewidth=1)
    axes[1, 1].set(xlim=(low, 1.001), ylim=(low, 1.001), xlabel="Mean-direction coverage",
                   ylabel="AGOP top-1 coverage", title="Held-out gradient energy: 20 queries")
    q = example["query"]
    fig.suptitle(f"Response explanation: query {q['event_id']}, {q['source']} → {q['destination']}")
    fig.tight_layout()
    fig.savefig(out / "response_profile.png", dpi=180)
    fig.savefig(out / "response_profile.pdf")
    plt.close(fig)
    lines = ["# A response-based AGOP explanation", "",
             "This prototype explains a query's sensitivity to historical event availability. It does not return a counterfactual or optimized event subset.", "",
             "M = mean(g g^T) = mu mu^T + C: mu is the signed average response, and C describes context variation of that response. The output is a geometric sensitivity description, not a causal or semantic account of the prediction.", "",
             "## What the cached 20-query profiles show", "",
             f"Mean-gradient energy fraction: {100*summary['mean_energy_fraction']:.2f}%. Context-variation fraction: {100*summary['covariance_energy_fraction']:.2f}%; variation outside the mean direction accounts for {100*summary['covariance_outside_mean_fraction']:.2f}% of total gradient energy.",
             f"On 16 held-out contexts/query, the AGOP top-1 direction covers {100*summary['heldout_top1_energy']:.2f}% of gradient energy; the mean-gradient direction covers {100*summary['heldout_mean_direction_energy']:.2f}%; top-2 AGOP covers {100*summary['heldout_top2_energy']:.2f}%.",
             f"Paired top-1 minus mean-direction difference: {100*summary['top1_minus_mean_direction']:.3f} percentage points, query-bootstrap interval [{100*summary['top1_minus_mean_bootstrap95'][0]:.3f}, {100*summary['top1_minus_mean_bootstrap95'][1]:.3f}]. Zero-mean profiles: {summary['zero_mean_queries']}.", "",
             "These contexts and targets were previously inspected. Coverage projects observed held-out gradients into the fitted subspace; it is not independent prediction accuracy, logit reconstruction or semantic validation.", "",
             f"## Example query {q['event_id']}: {q['source']} → {q['destination']}", "",
             "The first original plan query was chosen before these summaries were computed. Positive mean derivatives mean increasing event retention probability raises the expected logit on average across the sampled contexts. They are not additive attributions to the actual full-history logit.", "",
             "| Event | Endpoints | Lag / dataset time units | Mean response | Context SD | Positive-context fraction | Leading-mode loading |", "|---|---|---:|---:|---:|---:|---:|"]
    for e in example["events"]:
        lines.append(f"| {e['event_id']} | {e['source']} → {e['destination']} | {e['lag']:.1f} | {e['mean_derivative']:.4f} | {e['derivative_std']:.4f} | {100*e['positive_context_fraction']:.1f}% | {e['leading_mode_loading']:.4f} |")
    lines += ["", "![Response geometry and coverage](response_profile.png)", "",
              "A mode's eigenvector sign is arbitrary; it is oriented for display using the mean gradient. Loadings identify coordinated changes in event-retention probabilities, not semantic event concepts or interaction effects. Input coordinates belong to this query's 8-event panel and cannot be compared directly with another query's event coordinates.", "",
              "## Research positioning", "",
              "Gradient-second-moment eigendirections are established active-subspace tools ([Constantine and Gleich](https://arxiv.org/abs/1408.0545)); activity scores also have prior work ([Constantine and Diaz](https://arxiv.org/abs/1510.04361)). AGOP attribution is already studied for image classifiers ([Katakam](https://arxiv.org/abs/2605.12816)). This prototype is not a verified novel method.",
              "The possible research target is a useful and validated query-specific account of temporal response structure, including when context changes sensitivity direction rather than just magnitude. A spectrum or heatmap alone does not establish that contribution.", "",
              "No new training, targets, native outputs or gradients. Parent audit, input hashes, moment identities and original AGOP matrices are checked. Profiles and signed/variable components are retained in JSON; the standalone figure is available as PNG and PDF. Earlier selection results remain unchanged."]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--source", default=str(BASE / "runs/pilot20"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.output)
    else:
        run(args.output)
