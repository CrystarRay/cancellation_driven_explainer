"""Exact native small-panel AGOP feasibility experiment; see PROTOCOL.md."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sampling_cliff.data import load_config, load_dataset, target_from_id
from sampling_cliff.model import FrozenTGAT, sha256_file
from sampling_cliff.trace import trace_receptive_field, unique_event_ids

HERE = Path(__file__).resolve().parent
SEED = 20261027


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def setup(asset_root):
    config = load_config(ROOT / "configs/wikipedia.yaml")
    for key in ("events", "node_features", "edge_features", "checkpoint"):
        config["paths"][key] = str(Path(asset_root) / config["paths"][key])
    data = load_dataset(config, ROOT)
    return config, data, FrozenTGAT(data, config, ROOT)


def vertices(n):
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(float)


def expectation_gradient(values, contexts):
    """Exact derivative of a multilinear extension, including at 0/1."""
    n = contexts.shape[1]
    bits = vertices(n)
    gradients = np.empty_like(contexts, dtype=float)
    for i in range(n):
        low = np.flatnonzero(bits[:, i] == 0)
        other = np.arange(n) != i
        factors = np.where(bits[low][:, other][None, :, :] == 1,
                           contexts[:, None, other], 1 - contexts[:, None, other])
        gradients[:, i] = factors.prod(axis=2) @ (values[low + 2**i] - values[low])
    return gradients


def choose(matrix, bits, k):
    candidates = np.flatnonzero(bits.sum(axis=1) == k)
    deleted = 1 - bits[candidates]
    scores = np.einsum("bi,ij,bj->b", deleted, matrix, deleted)
    return int(candidates[np.argmin(scores)])


def prepare(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    config, data, frozen = setup(args.asset_root)
    manifest = {x["path"]: x for x in json.loads((ROOT / "LOCAL_ARTIFACTS.json").read_text())["files"]}
    assets = {}
    for key in ("events", "node_features", "edge_features", "checkpoint"):
        path = Path(config["paths"][key])
        relative = str(path.relative_to(args.asset_root))
        digest = sha256_file(path)
        if digest != manifest[relative]["sha256"]:
            raise RuntimeError(f"Asset differs from release manifest: {path}")
        assets[key] = {"path": str(path), "sha256": digest}
    rng = np.random.default_rng(SEED)
    start = int(len(data.events) * .85) + 1
    pool = rng.choice(np.arange(start, len(data.events) + 1), size=100, replace=False)
    cases, excluded = [], []
    for event_id in pool:
        target = target_from_id(data.events, int(event_id))
        trace = trace_receptive_field(frozen.neighbor_finder, target,
                                     num_layers=frozen.num_layers,
                                     num_neighbors=frozen.num_neighbors)
        direct = {x.event_id for x in trace if x.depth == 1}
        if len(direct) < 8:
            excluded.append(int(event_id))
            continue
        ordered = sorted(direct, key=lambda e: (float(data.events.iloc[e-1]["ts"]), e))
        panel = [ordered[i] for i in np.linspace(0, len(ordered)-1, 8).astype(int)]
        cases.append({"target": asdict(target), "panel": panel,
                      "support": sorted(unique_event_ids(trace))})
        if len(cases) == 20:
            break
    if len(cases) != 20:
        raise RuntimeError("Fewer than 20 structurally eligible targets")
    plan = {"anchor": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "asset_root": str(Path(args.asset_root).resolve()), "assets": assets,
            "seed": SEED, "cases": cases, "structurally_excluded": excluded,
            "protocol_sha256": sha256_file(HERE / "PROTOCOL.md"),
            "script_sha256": sha256_file(__file__), "python": sys.version,
            "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform()}
    write_json(out / "plan.json", plan)
    print(json.dumps({"planned_cases": len(cases), "plan": str(out / "plan.json")}))


def selections(grad, matrix, bits, k, rng):
    eig, vec = np.linalg.eigh(matrix)
    rank2 = (vec[:, -2:] * eig[-2:]) @ vec[:, -2:].T
    indices = np.argsort(-np.abs(grad), kind="stable")[:k]
    masks = {"recent": [sum(2**i for i in range(8-k, 8))],
             "gradient_abs": [int(sum(2**i for i in indices))],
             "gradient_joint": [choose(np.outer(grad, grad), bits, k)],
             "agop_diag": [choose(np.diag(np.diag(matrix)), bits, k)],
             "agop_full": [choose(matrix, bits, k)],
             "agop_rank2": [choose(rank2, bits, k)]}
    candidates = np.flatnonzero(bits.sum(axis=1) == k)
    masks["random"] = rng.choice(candidates, size=32, replace=True).tolist()
    return masks


def run(args):
    out = Path(args.output)
    plan = json.loads((out / "plan.json").read_text())
    if plan["script_sha256"] != sha256_file(__file__) or plan["protocol_sha256"] != sha256_file(HERE / "PROTOCOL.md"):
        raise RuntimeError("Code/protocol changed after plan lock")
    for asset in plan["assets"].values():
        if sha256_file(asset["path"]) != asset["sha256"]:
            raise RuntimeError("Asset changed after plan lock")
    _, data, frozen = setup(plan["asset_root"])
    tables = out / "tables"
    tables.mkdir(exist_ok=False)
    bits = vertices(8)
    start = time.perf_counter()
    rows = []
    for case in plan["cases"]:
        if time.perf_counter() - start > 1200:
            raise RuntimeError("Native-evaluation wall-time budget exceeded")
        target = target_from_id(data.events, case["target"]["event_id"])
        t0 = time.perf_counter()
        baseline = frozen.logit(target)
        panel = np.array(case["panel"])
        background = set(case["support"]) - set(case["panel"])
        values = np.array([frozen.logit(target, preserved_event_ids=background | set(panel[b.astype(bool)].tolist()))
                           for b in bits])
        if abs(values[-1] - baseline) > 1e-6:
            raise RuntimeError("All-preserved identity failed")
        native_seconds = time.perf_counter() - t0
        rng = np.random.default_rng(SEED + target.event_id)
        contexts = rng.uniform(.1, .9, size=(32, 8))
        t0 = time.perf_counter()
        gradients = expectation_gradient(values, contexts)
        grad = expectation_gradient(values, np.ones((1, 8)))[0]
        matrix = gradients[:16].T @ gradients[:16] / 16
        eig, vec = np.linalg.eigh(matrix)
        eig = np.maximum(eig[::-1], 0)
        energy = float(eig.sum())
        hold = gradients[16:]
        hold_energy = float((hold**2).sum())
        spectrum = {"eigenvalues": eig.tolist(),
                    "top2_energy": float(eig[:2].sum()/energy) if energy else None,
                    "rank90": int(np.searchsorted(np.cumsum(eig), .9*energy) + 1) if energy else 0,
                    "effective_rank": float(energy**2 / (eig**2).sum()) if energy else 0,
                    "heldout_top2_energy": float(((hold @ vec[:, -2:])**2).sum()/hold_energy) if hold_energy else None}
        gradient_seconds = time.perf_counter() - t0
        selection_rows = []
        for k in (2, 4, 6):
            t0 = time.perf_counter()
            masks = selections(grad, matrix, bits, k, rng)
            selection_seconds = time.perf_counter() - t0
            candidates = np.flatnonzero(bits.sum(axis=1) == k)
            oracle = int(candidates[np.argmin(np.abs(values[candidates] - baseline))])
            for method, chosen in masks.items():
                selected_values = values[chosen]
                probability = 1 / (1 + np.exp(-selected_values))
                original_p = 1 / (1 + np.exp(-baseline))
                selection_rows.append({"k": k, "method": method, "masks": chosen,
                                       "logits": selected_values.tolist(),
                                       "abs_logit_error": float(np.abs(selected_values - baseline).mean()),
                                       "abs_probability_error_pp": float(100*np.abs(probability - original_p).mean()),
                                       "decision_agreement": float(((selected_values >= 0) == (baseline >= 0)).mean()),
                                       "oracle_abs_logit_error": float(abs(values[oracle]-baseline)),
                                       "oracle_mask": oracle, "all_methods_selection_seconds": selection_seconds})
        np.savez(tables / f"{target.event_id}.npz", logits=values, contexts=contexts, gradients=gradients, matrix=matrix)
        row = {"event_id": target.event_id, "full_logit": baseline,
               "panel_empty_logit": float(values[0]), "identity_error": float(abs(values[-1]-baseline)),
               "native_table_forwards": 256, "native_identity_forwards": 1,
               "native_seconds": native_seconds, "expectation_gradient_evaluations": 33,
               "gradient_seconds": gradient_seconds, "spectrum": spectrum, "selections": selection_rows}
        write_json(tables / f"{target.event_id}.json", row)
        rows.append(row)
        print(json.dumps({"completed": len(rows), "event_id": target.event_id,
                          "rank90": spectrum["rank90"], "seconds": round(time.perf_counter()-start, 2)}), flush=True)
    write_json(out / "results.json", {"cases": rows, "seconds": time.perf_counter()-start,
                                     "plan_sha256": sha256_file(out / "plan.json")})


def audit(args):
    out = Path(args.output)
    plan = json.loads((out / "plan.json").read_text())
    results = json.loads((out / "results.json").read_text())
    if results["plan_sha256"] != sha256_file(out / "plan.json"):
        raise RuntimeError("Plan changed after measurement")
    _, data, frozen = setup(plan["asset_root"])
    calls, errors = 0, []
    bits = vertices(8)
    for case, result in zip(plan["cases"], results["cases"], strict=True):
        target = target_from_id(data.events, case["target"]["event_id"])
        assert target.event_id == result["event_id"]
        panel = np.array(case["panel"])
        background = set(case["support"]) - set(case["panel"])
        values = np.load(out / "tables" / f"{target.event_id}.npz")["logits"]
        checks = {0, 255}
        for selection in result["selections"]:
            for mask in selection["masks"]:
                assert int(bits[mask].sum()) == selection["k"]
                checks.add(mask)
            assert np.allclose(values[selection["masks"]], selection["logits"], atol=0, rtol=0)
        for mask in sorted(checks):
            preserved = background | set(panel[bits[mask].astype(bool)].tolist())
            observed = frozen.logit(target, preserved_event_ids=preserved)
            errors.append(abs(observed - values[mask]))
            calls += 1
    status = {"passed": bool(max(errors) <= 1e-6), "replayed_distinct_subsets": calls,
              "max_logit_error": float(max(errors)), "separately_loaded_model": True,
              "audit_script_sha256": sha256_file(__file__),
              "results_sha256": sha256_file(out / "results.json")}
    write_json(out / "audit.json", status)
    if not status["passed"]:
        raise RuntimeError("Native replay audit failed")
    print(json.dumps(status))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run", "audit"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--asset-root", default="/home/chenruizhang/projects/new_direction_for_tgnn")
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "audit": audit}[args.action](args)
