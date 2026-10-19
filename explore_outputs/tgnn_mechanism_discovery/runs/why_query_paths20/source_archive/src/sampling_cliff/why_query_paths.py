"""Bounded, offline top-root path diagnostics for the frozen TGAT crossing."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from .component_patching import PATCHES as OLD_PATCHES, _finder, _probe, _patch_run
from .data import load_config, load_dataset
from .dependency import compare_profiles
from .model import FrozenTGAT, sha256_file
from .root_attention import run_with_root_attention
from .summarize import distribution_record


ROUTES = ("routing", "residual", "merge_skip")
VARIANTS = {
    "+".join(subset): frozenset(subset)
    for size in range(1, 4)
    for subset in itertools.combinations(ROUTES, size)
}
VARIANTS.update({
    "packet": frozenset({"packet"}),
    "packet+query": frozenset({"packet", *ROUTES}),
    "attention_weights": frozenset({"attention_weights"}),
})
FULL_QUERY = "+".join(ROUTES)
TOLERANCE = 1e-5


def capture(frozen, probe, finder):
    """One full forward, with the untouched decoder input pair retained."""
    inputs = []
    handle = frozen.model.affinity_score.register_forward_pre_hook(
        lambda _module, args: inputs.append(tuple(x.detach().clone() for x in args))
    )
    try:
        run = run_with_root_attention(
            frozen, probe.target, neighbor_finder=finder, side=probe.root_side
        )
    finally:
        handle.remove()
    if len(inputs) != 1:
        raise RuntimeError(f"Expected one decoder call, got {len(inputs)}")
    return run, inputs[0]


def query_tensor(state):
    src = state.src.unsqueeze(1)
    return torch.cat((src, torch.zeros_like(src), state.src_t), dim=2)


def aligned_attention(donor, recipient, donor_event_id, recipient_event_id):
    aligned = torch.zeros_like(donor.attention)
    for index, event_id in enumerate(recipient.event_ids[0]):
        if event_id == 0:
            continue
        source_id = donor_event_id if event_id == recipient_event_id else int(event_id)
        aligned[:, index] = donor.attention[:, donor.slot(source_id)]
    if not torch.allclose(aligned.sum(1), donor.attention.sum(1), atol=TOLERANCE, rtol=0):
        raise RuntimeError("Event alignment changed attention mass")
    if torch.any(aligned[:, recipient.mask[0]] != 0):
        raise RuntimeError("Aligned attention assigned mass to masked slots")
    return aligned


def replay_root(module, recipient, donor, donor_event_id, recipient_event_id, routes):
    """Split the query's score, LayerNorm residual and merger-skip routes.

    Hooks exist only during this nonrecursive module replay. The score route
    changes w_qs input only; the residual route changes the additive q before
    LayerNorm; merge_skip changes only the merger's second input.
    """
    seq, seq_e, seq_t = recipient.seq.clone(), recipient.seq_e.clone(), recipient.seq_t.clone()
    if "packet" in routes:
        i, j = recipient.slot(recipient_event_id), donor.slot(donor_event_id)
        for value, source in ((seq, donor.seq), (seq_e, donor.seq_e), (seq_t, donor.seq_t)):
            value[:, i] = source[:, j]
    handles = []
    if "routing" in routes:
        handles.append(module.multi_head_target.w_qs.register_forward_pre_hook(
            lambda _module, _args: (query_tensor(donor),)
        ))
    if "residual" in routes:
        delta = query_tensor(donor) - query_tensor(recipient)
        handles.append(module.multi_head_target.layer_norm.register_forward_pre_hook(
            lambda _module, args: (args[0] + delta,)
        ))
    if "merge_skip" in routes:
        handles.append(module.merger.register_forward_pre_hook(
            lambda _module, args: (args[0], donor.src)
        ))
    if "attention_weights" in routes:
        attention = aligned_attention(donor, recipient, donor_event_id, recipient_event_id)

        def weights_hook(_module, args, _output):
            weights = attention.unsqueeze(1)
            return torch.bmm(weights, args[2]), weights

        handles.append(module.multi_head_target.attention.register_forward_hook(weights_hook))
    try:
        with torch.no_grad():
            return module(
                recipient.src, recipient.src_t, seq, seq_t, seq_e, recipient.mask
            )[0]
    finally:
        for handle in handles:
            handle.remove()


def score_root(decoder, pair, local, side):
    embeddings = list(pair)
    embeddings[0 if side == "source" else 1] = local
    with torch.no_grad():
        return float(decoder(*embeddings).item())


def affine_decoder(decoder, pair):
    anchor = tuple(value.detach().clone().requires_grad_(True) for value in pair)
    with torch.enable_grad():
        output = decoder(*anchor)
        gradients = torch.autograd.grad(output.sum(), anchor)

    def score(values):
        with torch.no_grad():
            result = output.detach().clone()
            for value, origin, gradient in zip(values, anchor, gradients):
                result += ((value - origin.detach()) * gradient).sum()
            return float(result.item())

    return score


def l1(values):
    return float(np.abs(values).sum())


def raw_recomposition(outside, inside):
    return np.asarray(inside, dtype=np.float64) - np.asarray(outside, dtype=np.float64)


def run_case(frozen, case):
    probe = _probe(case["probe"])
    panel = [int(e) for e in case["dependency_profile"]["event_ids"]
             if int(e) not in {probe.displaced_event_id, probe.retimed_event_id}]
    module = frozen.model.attn_model_list[frozen.num_layers - 1]
    decoder = frozen.model.affinity_score
    finders = [_finder(frozen.neighbor_finder, probe, timestamp) for timestamp in
               (probe.crossing_outside_time, probe.crossing_inside_time)]
    baselines = [capture(frozen, probe, finder) for finder in finders]
    outside, inside = (value[0] for value in baselines)
    outside_ids = set(outside.state.event_ids[0]) - {0}
    inside_ids = set(inside.state.event_ids[0]) - {0}
    if inside_ids != (outside_ids - {probe.displaced_event_id}) | {probe.retimed_event_id}:
        raise RuntimeError("Root admission identity failed")
    affine = affine_decoder(decoder, baselines[0][1])
    errors = {"natural_replay": 0.0, "self_transplant": 0.0,
              "full_query_reference": 0.0, "packet_query_reference": 0.0,
              "affine_anchor": abs(affine(baselines[0][1]) - outside.logit)}

    def evaluate(captures, check_reference=False):
        donor, recipient = (value[0].state for value in captures)
        result = {"outside": captures[0][0].logit, "inside": captures[1][0].logit,
                  "affine_outside": affine(captures[0][1]),
                  "affine_inside": affine(captures[1][1])}
        for run, pair in captures:
            local = replay_root(module, run.state, run.state, probe.retimed_event_id,
                                probe.retimed_event_id, frozenset())
            errors["natural_replay"] = max(
                errors["natural_replay"], float((local - run.state.local).abs().max()),
                abs(score_root(decoder, pair, local, probe.root_side) - run.logit))
        for name, routes in VARIANTS.items():
            local = replay_root(module, recipient, donor, probe.displaced_event_id,
                                probe.retimed_event_id, routes)
            result[name] = score_root(decoder, captures[1][1], local, probe.root_side)
        # Every intervention branch has an independent self-transplant null.
        for name, routes in VARIANTS.items():
            local = replay_root(module, recipient, recipient, probe.retimed_event_id,
                                probe.retimed_event_id, routes)
            errors["self_transplant"] = max(
                errors["self_transplant"], float((local - recipient.local).abs().max()),
                abs(score_root(decoder, captures[1][1], local, probe.root_side)
                    - captures[1][0].logit))
        if check_reference:
            for name, old_name in ((FULL_QUERY, "root_query"),
                                   ("packet+query", "candidate_content_time_and_root_query")):
                reference = _patch_run(frozen, probe, finders[1], donor, OLD_PATCHES[old_name])
                key = "full_query_reference" if name == FULL_QUERY else "packet_query_reference"
                errors[key] = max(errors[key], abs(reference.logit - result[name]))
        if max(errors.values()) > TOLERANCE:
            raise RuntimeError(f"Identity gate failed: {errors}")
        return result

    baseline_scores = evaluate(baselines, check_reference=True)
    effects = {name: [] for name in baseline_scores}
    for event_id in panel:
        deleted = [capture(frozen, probe, _finder(
            frozen.neighbor_finder, probe, timestamp, masked_event_id=event_id
        )) for timestamp in (probe.crossing_outside_time, probe.crossing_inside_time)]
        scores = evaluate(deleted)
        for name, baseline in baseline_scores.items():
            effects[name].append(baseline - scores[name])

    natural_d = raw_recomposition(effects["outside"], effects["inside"])
    affine_d = raw_recomposition(effects["affine_outside"], effects["affine_inside"])
    natural_l1 = l1(natural_d)
    reference = dict(zip(panel, effects["outside"]))
    natural_nl1 = compare_profiles(reference, dict(zip(panel, effects["inside"])))['normalized_l1']
    patches = {}
    for name in VARIANTS:
        remaining = raw_recomposition(effects["outside"], effects[name])
        distance = compare_profiles(reference, dict(zip(panel, effects[name])))['normalized_l1']
        patches[name] = {
            "raw_l1_remaining": l1(remaining),
            "raw_l1_reduction": natural_l1 - l1(remaining),
            "nl1_remaining": distance, "nl1_reduction": natural_nl1 - distance,
        }
    interaction = (np.asarray(effects["packet+query"]) - np.asarray(effects["packet"])
                   - np.asarray(effects[FULL_QUERY]) + np.asarray(effects["inside"]))
    denominator = float(np.linalg.norm(natural_d) * np.linalg.norm(affine_d))
    return {
        "target_event_id": probe.target.event_id, "root_side": probe.root_side,
        "panel_event_ids": panel, "baseline_scores": baseline_scores,
        "effects": effects, "natural_raw_l1": natural_l1, "natural_nl1": natural_nl1,
        "patches": patches, "packet_query_signed_interaction": interaction.tolist(),
        "packet_query_interaction_l1": l1(interaction),
        "decoder": {
            "natural_recomposition": natural_d.tolist(),
            "affine_recomposition": affine_d.tolist(),
            "nonlinear_residual": (natural_d - affine_d).tolist(),
            "affine_l1": l1(affine_d),
            "affine_to_natural_l1_ratio": l1(affine_d) / natural_l1 if natural_l1 > 1e-12 else None,
            "residual_to_natural_l1_ratio": l1(natural_d - affine_d) / natural_l1 if natural_l1 > 1e-12 else None,
            "cosine": float(natural_d @ affine_d / denominator) if denominator > 1e-12 else None,
        },
        "identity_errors": errors, "identity_passed": max(errors.values()) <= TOLERANCE,
    }


def summarize(cases, seed):
    def dist(values):
        return distribution_record([float(x) for x in values if x is not None], seed)

    summary = {"natural_raw_l1": dist(c["natural_raw_l1"] for c in cases), "patches": {}}
    for name in VARIANTS:
        summary["patches"][name] = {
            key: dist(c["patches"][name][key] for c in cases)
            for key in ("raw_l1_reduction", "nl1_reduction")}
        summary["patches"][name]["positive_raw_reduction_count"] = sum(
            c["patches"][name]["raw_l1_reduction"] > 0 for c in cases)
    summary["routing_paired_advantage"] = {
        name: dist(c["patches"]["routing"]["raw_l1_reduction"]
                   - c["patches"][name]["raw_l1_reduction"] for c in cases)
        for name in ("residual", "merge_skip")}
    summary["decoder"] = {key: dist(c["decoder"][key] for c in cases) for key in
                          ("affine_to_natural_l1_ratio", "residual_to_natural_l1_ratio", "cosine")}
    summary["packet_query_interaction_l1"] = dist(c["packet_query_interaction_l1"] for c in cases)
    return summary


def write_result(destination, result):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.count <= 20:
        parser.error("The preregistered bounded diagnostic permits 1 through 20 cases")
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2]
    config = load_config(args.config)
    if args.asset_root:
        for name in ("events", "node_features", "edge_features", "checkpoint"):
            original = Path(config["paths"][name])
            config["paths"][name] = str(args.asset_root.resolve() / config["dataset"] / original.name)
    source = json.loads(Path(args.input).read_text())
    if len(source["cases"]) < args.count:
        raise ValueError("Input does not contain the requested case count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "running_exploratory_diagnostic", "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config, "invocation": sys.argv, "case_count_requested": args.count,
        "scope": "matched-deletion, forward outside-to-inside top-root hybrid restoration; not natural necessity",
        "deletion_semantics": "full-trace-union non-boundary mask-after-top-k without backfill",
        "tolerance": TOLERANCE, "seed": config["seed"], "cases": [],
        "environment": {"python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
                        "torch_threads": torch.get_num_threads()},
        "hashes": {"input": sha256_file(args.input), "config": sha256_file(args.config),
                   "source": sha256_file(__file__),
                   "vendor": sha256_file(root / "vendor/qiea/TGNNmodels/xgraph/models/ext/tgat/module.py"),
                   "preregistration": sha256_file(root / "explore_outputs/tgnn_mechanism_discovery/PREREG_WHY_QUERY_PATHS.md")},
    }
    started = time.monotonic()
    try:
        data = load_dataset(config, root)
        frozen = FrozenTGAT(data, config, root)
        result["hashes"]["assets"] = {name: sha256_file(config["paths"][name]) for name in
                                        ("events", "node_features", "edge_features", "checkpoint")}
        # The read-only override must resolve to exactly the frozen original assets.
        for name, expected in source.get("assets", {}).items():
            if name.endswith("_sha256"):
                asset = name.removesuffix("_sha256")
                if asset in result["hashes"]["assets"] and result["hashes"]["assets"][asset] != expected:
                    raise RuntimeError(f"Frozen asset hash mismatch: {asset}")
        for case in source["cases"][:args.count]:
            result["cases"].append(run_case(frozen, case))
            result["elapsed_seconds"] = time.monotonic() - started
            write_result(args.output, result)
            print(json.dumps({"completed": len(result["cases"]), "target": result["cases"][-1]["target_event_id"],
                              "seconds": round(result["elapsed_seconds"], 2)}), flush=True)
        result["summary"] = summarize(result["cases"], int(config["seed"]))
        result["status"] = "completed_exploratory_diagnostic"
        result["all_identity_gates_passed"] = all(c["identity_passed"] for c in result["cases"])
    except Exception as error:
        result["status"] = "failed_exploratory_diagnostic"
        result["error"] = repr(error)
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        write_result(args.output, result)


if __name__ == "__main__":
    main()
