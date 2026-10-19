"""Post-first-round affine packet/query factorial on the same frozen cases."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .component_patching import _finder, _probe
from .data import load_config, load_dataset
from .model import FrozenTGAT, sha256_file
from .summarize import distribution_record
from .why_query_paths import (
    FULL_QUERY, TOLERANCE, VARIANTS, affine_decoder, capture, l1, replay_root,
    score_root, write_result,
)


PATCHES = ("packet", FULL_QUERY, "packet+query")


def run_case(frozen, case, reference):
    probe = _probe(case["probe"])
    panel = reference["panel_event_ids"]
    top = frozen.model.attn_model_list[frozen.num_layers - 1]
    decoder = frozen.model.affinity_score

    def traces(event_id=None):
        return [capture(frozen, probe, _finder(frozen.neighbor_finder, probe, timestamp,
                                             masked_event_id=event_id))
                for timestamp in (probe.crossing_outside_time, probe.crossing_inside_time)]

    baseline = traces()
    affine = affine_decoder(decoder, baseline[0][1])
    identity_error = 0.0

    def evaluate(captures):
        nonlocal identity_error
        result = {"actual:outside": captures[0][0].logit, "actual:inside": captures[1][0].logit,
                  "affine:outside": affine(captures[0][1]), "affine:inside": affine(captures[1][1])}
        donor, recipient = (r[0].state for r in captures)
        for run, pair in captures:
            local = replay_root(top, run.state, run.state, probe.retimed_event_id,
                                probe.retimed_event_id, frozenset())
            identity_error = max(identity_error, float((local - run.state.local).abs().max()),
                                 abs(score_root(decoder, pair, local, probe.root_side) - run.logit))
        for name in PATCHES:
            local = replay_root(top, recipient, donor, probe.displaced_event_id,
                                probe.retimed_event_id, VARIANTS[name])
            pair = list(captures[1][1])
            pair[0 if probe.root_side == "source" else 1] = local
            result[f"actual:{name}"] = score_root(decoder, pair, local, probe.root_side)
            result[f"affine:{name}"] = affine(pair)
            null = replay_root(top, recipient, recipient, probe.retimed_event_id,
                               probe.retimed_event_id, VARIANTS[name])
            identity_error = max(identity_error, float((null - recipient.local).abs().max()))
        if identity_error > TOLERANCE:
            raise RuntimeError(f"Replay/self identity failed: {identity_error}")
        return result

    bases = evaluate(baseline)
    baseline_error = max(abs(bases[f"actual:{name}"] - reference["baseline_scores"][name])
                         for name in ("outside", "inside", *PATCHES))
    effects = {name: [] for name in bases}
    for event_id in panel:
        deleted = evaluate(traces(event_id))
        for name, value in bases.items():
            effects[name].append(value - deleted[name])
    reference_error = baseline_error
    for name in ("outside", "inside", *PATCHES):
        reference_error = max(reference_error, float(np.max(np.abs(
            np.asarray(effects[f"actual:{name}"]) - reference["effects"][name]))))
    for name in ("outside", "inside"):
        reference_error = max(reference_error, float(np.max(np.abs(
            np.asarray(effects[f"affine:{name}"]) - reference["effects"][f"affine_{name}"]))))
    vectors = {}
    for mode in ("actual", "affine"):
        vectors[mode] = (np.asarray(effects[f"{mode}:packet+query"])
                         - np.asarray(effects[f"{mode}:packet"])
                         - np.asarray(effects[f"{mode}:{FULL_QUERY}"])
                         + np.asarray(effects[f"{mode}:inside"]))
    reference_error = max(reference_error, float(np.max(np.abs(
        vectors["actual"] - reference["packet_query_signed_interaction"]))))
    if reference_error > TOLERANCE:
        raise RuntimeError(f"Frozen first-round reference mismatch: {reference_error}")
    cosine_denominator = float(np.linalg.norm(vectors["actual"]) * np.linalg.norm(vectors["affine"]))
    return {
        "target_event_id": reference["target_event_id"], "panel_event_ids": panel,
        "effects": effects, "actual_interaction": vectors["actual"].tolist(),
        "affine_interaction": vectors["affine"].tolist(),
        "nonlinear_residual": (vectors["actual"] - vectors["affine"]).tolist(),
        "actual_l1": l1(vectors["actual"]), "affine_l1": l1(vectors["affine"]),
        "residual_l1": l1(vectors["actual"] - vectors["affine"]),
        "cosine": float(vectors["actual"] @ vectors["affine"] / cosine_denominator)
                  if cosine_denominator > 1e-12 else None,
        "identity_error": identity_error, "frozen_reference_error": reference_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("wikipedia", "reddit"), required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2]
    base = root / "explore_outputs/tgnn_mechanism_discovery"
    config_path = root / f"configs/{args.dataset}_batch.yaml"
    input_path = base / f"results/{args.dataset}_full_panel100.json"
    reference_path = base / f"results/why_query_paths_{args.dataset}20.json"
    source, reference = (json.loads(path.read_text()) for path in (input_path, reference_path))
    assert reference["status"] == "completed_exploratory_diagnostic" and len(reference["cases"]) == 20
    config = load_config(config_path)
    for key in ("events", "node_features", "edge_features", "checkpoint"):
        config["paths"][key] = str(args.asset_root.resolve() / args.dataset / Path(config["paths"][key]).name)
    destination = base / f"results/why_affine_factorial_{args.dataset}20.json"
    result = {"status": "running_exploratory_followup", "dataset": args.dataset,
              "created_at": datetime.now(timezone.utc).isoformat(), "invocation": sys.argv,
              "reference_environment": reference["environment"], "config": config, "cases": [],
              "hashes": {"source": sha256_file(__file__), "query_paths_source": sha256_file(
                  root / "src/sampling_cliff/why_query_paths.py"), "input": sha256_file(input_path),
                  "reference": sha256_file(reference_path), "config": sha256_file(config_path),
                  "protocol": sha256_file(base / "PREREG_WHY_AFFINE_FACTORIAL.md")}}
    start = time.monotonic()
    try:
        for name, expected in reference["hashes"]["assets"].items():
            if sha256_file(config["paths"][name]) != expected:
                raise RuntimeError(f"Asset mismatch: {name}")
        result["hashes"]["assets"] = reference["hashes"]["assets"]
        frozen = FrozenTGAT(load_dataset(config, root), config, root)
        for case, previous in zip(source["cases"][:20], reference["cases"]):
            result["cases"].append(run_case(frozen, case, previous))
            result["elapsed_seconds"] = time.monotonic() - start
            write_result(destination, result)
            print(json.dumps({"completed": len(result["cases"]), "seconds": round(result["elapsed_seconds"], 2)}), flush=True)
        result["summary"] = {
            key: distribution_record([c[key] for c in result["cases"] if c[key] is not None], int(config["seed"]))
            for key in ("actual_l1", "affine_l1", "residual_l1", "cosine")}
        result["affine_above_floor_count"] = sum(c["affine_l1"] > 1e-4 for c in result["cases"])
        result["upstream_nonadditivity_gate"] = result["affine_above_floor_count"] >= 16
        result["status"] = "completed_exploratory_followup"
    except Exception as error:
        result["status"] = "failed_exploratory_followup"
        result["error"] = repr(error)
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - start
        write_result(destination, result)


if __name__ == "__main__":
    main()
