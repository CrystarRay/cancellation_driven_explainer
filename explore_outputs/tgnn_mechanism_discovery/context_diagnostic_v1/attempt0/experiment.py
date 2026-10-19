"""Prospective context-sensitivity diagnostic; frozen native TGAT only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tarfile
import time

import numpy as np
import torch

from sampling_cliff.data import load_config
from sampling_cliff.exact_cancellation import (cancellation_record, packet_partition,
    physical_paths, route_inputs, route_score)
from sampling_cliff.history_prediction import _load, _probe
from sampling_cliff.model import sha256_file
from sampling_cliff.overlay import RetimedNeighborFinder
from sampling_cliff.path_direction import NAMES, _groups, local_changes
from sampling_cliff.selection import select_boundary_probes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.parent
SEED = 20261018
DATASETS = ("wikipedia", "reddit")
SIMPLE = ["net", "abs_net", "logit", "confidence", "age", "field_size",
          "path_count", "pair_frequency", "local_change_norm"]
STRENGTH = SIMPLE + ["abs_direct", "path_budget", "max_path", "abs_interaction"]
AUGMENTED = STRENGTH + ["opposed", "release_fraction"]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def read(path):
    return json.loads(Path(path).read_text())


def stamp():
    return datetime.now(timezone.utc).isoformat()


def priority(dataset, target, kind, event):
    return hashlib.sha256(f"{SEED}:{dataset}:{target}:{kind}:{event}".encode()).hexdigest()


def previous_ids(dataset):
    paths = sorted(set(BASE.glob(f"{dataset}_*selection.json")) |
                   set((BASE / "results").glob(f"{dataset}_*selection.json")) |
                   set((BASE / "results").glob(f"{dataset}_*plans.json")) |
                   set((BASE / "results").glob(f"{dataset}_*plan.json")))
    sota = BASE.parent / "tgnn_sota_comparison/runs"
    paths += sorted((sota / "qiea_cross_model_v1").glob(f"*_{dataset}/*plan.json"))
    if dataset == "wikipedia":
        paths += sorted((sota / "qiea_combination_v1").glob("*plan.json"))
    contexts, targets = set(), set()

    def walk(value):
        if isinstance(value, dict):
            if "context_node" in value:
                contexts.add(int(value["context_node"]))
            if "target_event_id" in value:
                targets.add(int(value["target_event_id"]))
            target = value.get("target")
            if isinstance(target, dict) and "event_id" in target:
                targets.add(int(target["event_id"]))
            elif isinstance(target, list) and len(target) == 4:
                targets.add(int(target[-1]))
            contexts.update(int(x) for x in value.get("excluded_contexts", []))
            targets.update(int(x) for x in value.get("excluded_targets", []))
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    for path in paths:
        walk(read(path))
    return contexts, targets, paths


def plan(dataset):
    config, data, frozen = _load(dataset)
    old_path = BASE / "results" / f"{dataset}_cancellation_condition_features.json"
    development = [case["probe"] for case in read(old_path)["cases"][:40]]
    contexts, targets, inputs = previous_ids(dataset)
    # Explicitly exclude development even if a historical manifest is incomplete.
    contexts.update(row["context_node"] for row in development)
    targets.update(row["target"]["event_id"] for row in development)
    probes, manifest = select_boundary_probes(data.events, frozen.neighbor_finder,
        dataset=dataset, seed=int(config["seed"]), test_start_ratio=.85,
        target_count=len(data.events), k=10)
    confirmation = [p.to_dict() for p in probes if p.context_node not in contexts
                    and p.target.event_id not in targets][:60]
    if len(confirmation) != 60:
        raise RuntimeError(f"Insufficient new targets: {len(confirmation)}; no replacement policy")
    planned = {}
    for cohort, rows in (("development", development), ("confirmation", confirmation)):
        cases = []
        for row in rows:
            probe = _probe(row)
            roots, _, lower_ids = _groups(frozen.neighbor_finder, probe, 10)
            root_set = set(int(x) for x in roots.ravel()) - {0}
            context = sorted(root_set, key=lambda e: priority(dataset, probe.target.event_id, "context", e))[:3]
            history = set.union(root_set, *(set(int(x) for x in ids.ravel()) for ids in lower_ids)) - {0}
            eligible = []
            for event in history - set(context):
                count = 0
                for group, ids in enumerate(lower_ids):
                    for slot in np.flatnonzero(np.any(ids == event, axis=1)):
                        if group % 2 == 0 or int(roots[group // 2, slot]) not in (0, event):
                            count += 1
                if count >= 2:
                    eligible.append(event)
            panel = sorted(eligible, key=lambda e: priority(dataset, probe.target.event_id, "panel", e))[:12]
            cases.append({"probe": row, "context_masks": context, "panel": panel,
                          "root_ids": roots.tolist(), "field_size": len(history),
                          "eligible_panel_size": len(eligible),
                          "eligible": bool(panel and context)})
        planned[cohort] = cases
    save(HERE / dataset / "plan.json", {"dataset": dataset, "created_at": stamp(),
        "cohorts": planned, "selection_method": manifest["method"],
        "excluded_contexts": sorted(contexts), "excluded_targets": sorted(targets),
        "prior_inputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in [old_path, *inputs]}})
    print(json.dumps({"stage": "plan", "dataset": dataset,
        "eligible": {c: sum(x["eligible"] for x in rows) for c, rows in planned.items()}}), flush=True)


def capture(frozen, probe):
    """Record the original native forward; no timestamp or root-window overrides."""
    roots, specs, lower_ids = _groups(frozen.neighbor_finder, probe, frozen.num_neighbors)
    lower, top = [], []

    def lower_pre(_module, args):
        index = len(lower)
        lower.append({"ids": lower_ids[index], "cutoffs": np.asarray(specs[index][1]).tolist(),
                      "packet": {name: x.detach().cpu().clone() for name, x in zip(NAMES, args)}})

    def lower_post(_module, _args, output):
        lower[-1]["local"] = output[0].detach().cpu().clone()

    def top_pre(_module, args):
        top.append({name: x.detach().cpu().clone() for name, x in zip(NAMES, args)})

    model = frozen.model
    handles = [model.attn_model_list[0].register_forward_pre_hook(lower_pre),
               model.attn_model_list[0].register_forward_hook(lower_post),
               model.attn_model_list[-1].register_forward_pre_hook(top_pre)]
    try:
        logit = frozen.logit(probe.target)
    finally:
        for handle in handles:
            handle.remove()
    assert len(lower) == 4 and len(top) == 2
    return {"logit": logit, "lower": lower, "top": top, "root_ids": roots,
            "target_time": probe.target.timestamp}


def native(frozen, probe, masked):
    return frozen.logit(probe.target, neighbor_finder=RetimedNeighborFinder(
        frozen.neighbor_finder, masked_event_ids=set(masked)))


def clamped(frozen, probe, baseline, event, inputs):
    """Independent native B-mask forward with top packet projection hooks."""
    finder = RetimedNeighborFinder(frozen.neighbor_finder, masked_event_ids={event})
    roots = _groups(finder, probe, frozen.num_neighbors)[0]
    counters = {"top": 0, "key": 0, "value": 0}

    def top_hook(_module, args):
        side = counters["top"]
        counters["top"] += 1
        return (inputs[side]["src"], *args[1:])

    def projection(kind):
        def hook(_module, args):
            side = counters[kind]
            counters[kind] += 1
            values = args[0].clone()
            width = inputs[side][kind].shape[-1]
            mapping = {int(e): i for i, e in enumerate(baseline["root_ids"][side]) if e}
            for slot, edge in enumerate(roots[side]):
                if edge:
                    values[:, slot, :width] = inputs[side][kind][:, mapping[int(edge)]]
            return (values,)
        return hook

    layer = frozen.model.attn_model_list[-1]
    handles = [layer.register_forward_pre_hook(top_hook),
               layer.multi_head_target.w_ks.register_forward_pre_hook(projection("key")),
               layer.multi_head_target.w_vs.register_forward_pre_hook(projection("value"))]
    try:
        value = frozen.logit(probe.target, neighbor_finder=finder)
    finally:
        for handle in handles:
            handle.remove()
    assert counters == {"top": 2, "key": 2, "value": 2}
    return value


def features_case(frozen, events, planned):
    probe = _probe(planned["probe"])
    base = capture(frozen, probe)
    if base["root_ids"].tolist() != planned["root_ids"]:
        raise RuntimeError("Planned/native root neighborhoods changed")
    errors = {"empty_wrapper": abs(native(frozen, probe, []) - base["logit"]),
              "no_future_leakage": abs(native(frozen, probe, [probe.target.event_id]) - base["logit"]),
              "unmasked_route": abs(route_score(frozen, base) - base["logit"]),
              "full_recomposition": 0., "native_partial_routes": 0.}
    changes = local_changes(frozen, base, planned["panel"])
    rows = []
    for event in planned["panel"]:
        delta = changes[event]
        paths = physical_paths(base, event, delta)
        assert len(paths) >= 2
        focal = min(paths, key=lambda p: (-p["delta_norm"], p["group"], p["row"]))
        selected = packet_partition(delta, paths, focal["name"])
        complement = packet_partition(delta, paths, focal["name"], complement=True)
        d0 = base["logit"] - route_score(frozen, base, event, delta, bits=0)
        dp = base["logit"] - route_score(frozen, base, event, selected)
        dc = base["logit"] - route_score(frozen, base, event, complement)
        da_route = base["logit"] - route_score(frozen, base, event, delta)
        masked_logit = native(frozen, probe, [event])
        da = base["logit"] - masked_logit
        errors["full_recomposition"] = max(errors["full_recomposition"], abs(da_route - da))
        physical = cancellation_record(d0, dp, dc, da, True)
        if event == planned["panel"][0]:
            for partial, expected in ((selected, dp), (complement, dc)):
                got = base["logit"] - clamped(frozen, probe, base, event,
                                              route_inputs(frozen, base, event, partial))
                errors["native_partial_routes"] = max(errors["native_partial_routes"], abs(got - expected))
        ep, ec, ea = physical["ep"], physical["ec"], physical["ea"]
        budget = abs(ep) + abs(ec)
        maximum = max(abs(ep), abs(ec))
        opposed = float(ep * ec < 0)
        release = opposed * max(0., maximum - abs(ea)) / max(budget, 1e-12)
        row = events.iloc[event - 1]
        nodes, _, _ = frozen.neighbor_finder.find_before(int(row.u), probe.target.timestamp)
        frequency = int(np.sum(nodes == int(row.i)))
        norm = math.sqrt(sum(p["delta_norm"] ** 2 for p in paths))
        probability = 1. / (1. + math.exp(-base["logit"]))
        feature = {"net": da, "abs_net": abs(da), "logit": base["logit"],
            "confidence": abs(probability - .5), "age": math.log1p(probe.target.timestamp - float(row.ts)),
            "field_size": math.log1p(planned["field_size"]), "path_count": math.log1p(len(paths)),
            "pair_frequency": math.log1p(frequency), "local_change_norm": math.log1p(norm),
            "abs_direct": abs(d0), "path_budget": budget, "max_path": maximum,
            "abs_interaction": abs(physical["interaction"]), "opposed": opposed,
            "release_fraction": release}
        assert np.isfinite(list(feature.values())).all()
        rows.append({"event_id": event, "features": feature, "physical": physical,
                     "paths": paths, "focal_name": focal["name"],
                     "masked_logit": masked_logit, "da_route": da_route})
    for key, value in errors.items():
        tol = 1e-5 if key in ("full_recomposition", "native_partial_routes") else 1e-6
        if value > tol:
            raise RuntimeError(f"Native identity failure {key}: {value}, target {probe.target.event_id}")
    return {"target_event_id": probe.target.event_id, "logit": base["logit"], "rows": rows, "errors": errors}


def outcomes_case(frozen, planned, features):
    probe = _probe(planned["probe"])
    bases = {str(c): native(frozen, probe, [c]) for c in planned["context_masks"]}
    rows = []
    for feature in features["rows"]:
        event = feature["event_id"]
        assert event not in planned["context_masks"]
        contexts = []
        for c in planned["context_masks"]:
            both = native(frozen, probe, [c, event])
            effect = bases[str(c)] - both
            shift = abs(effect - feature["features"]["net"])
            contexts.append({"masked_context_event": c, "context_logit": bases[str(c)],
                             "both_masked_logit": both, "effect": effect, "abs_change": shift})
        if contexts:
            rows.append({"event_id": event, "contexts": contexts,
                         "y": float(np.mean([x["abs_change"] for x in contexts]))})
    return {"target_event_id": probe.target.event_id, "rows": rows}


def check_lock():
    lock = read(HERE / "source_lock.json")
    for path, digest in lock["files"].items():
        if sha256_file(ROOT / path) != digest:
            raise RuntimeError(f"Locked input changed: {path}")


def freeze():
    files = [*HERE.glob("*.py"), *HERE.glob("*.sh"), HERE / "PROTOCOL.md",
             *sorted((ROOT / "src/sampling_cliff").glob("*.py")),
             *sorted((ROOT / "vendor").rglob("*.py"))]
    for dataset in DATASETS:
        files.append(HERE / dataset / "plan.json")
        config_path = ROOT / f"configs/{dataset}_full_panel.yaml"
        files.append(config_path)
        config = load_config(config_path)
        files.extend(ROOT / config["paths"][name] for name in ("events", "node_features", "edge_features", "checkpoint"))
    files = sorted(set(files))
    record = {"created_at": stamp(), "git_head": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
        "files": {str(p.relative_to(ROOT)): sha256_file(p) for p in files}}
    save(HERE / "source_lock.json", record)
    with tarfile.open(HERE / "sources.tar.gz", "x:gz") as archive:
        for path in files:
            if path.suffix not in (".npy", ".pth", ".csv"):
                archive.add(path, arcname=str(path.relative_to(ROOT)))


def run(stage, dataset, cohort):
    if stage not in ("plan", "smoke"):
        check_lock()
    if stage == "plan":
        plan(dataset)
        return
    _, data, frozen = _load(dataset)
    planned = read(HERE / dataset / "plan.json")["cohorts"][cohort]
    started = time.monotonic()
    if stage == "smoke":
        result = []
        for case in planned[:2]:
            f = features_case(frozen, data.events, case)
            result.append({"features": f, "outcomes": outcomes_case(frozen, case, f)})
        save(HERE / dataset / "smoke.json", result)
    elif stage == "features":
        result = []
        for i, case in enumerate(planned):
            result.append(features_case(frozen, data.events, case))
            if (i + 1) % 10 == 0:
                print(json.dumps({"stage": stage, "dataset": dataset, "cohort": cohort,
                                  "done": i + 1, "seconds": time.monotonic() - started}), flush=True)
        save(HERE / dataset / f"{cohort}_features.json", {"cases": result,
            "source_lock_sha256": sha256_file(HERE / "source_lock.json"), "created_at": stamp()})
    else:
        source = HERE / dataset / f"{cohort}_features.json"
        features = read(source)["cases"]
        if cohort == "confirmation":
            lock = read(HERE / "prediction_lock.json")
            for path, digest in lock["files"].items():
                if sha256_file(HERE / path) != digest:
                    raise RuntimeError(f"Prediction changed: {path}")
        result = []
        for i, (case, feat) in enumerate(zip(planned, features)):
            assert case["probe"]["target"]["event_id"] == feat["target_event_id"]
            result.append(outcomes_case(frozen, case, feat))
            if (i + 1) % 10 == 0:
                print(json.dumps({"stage": stage, "dataset": dataset, "cohort": cohort,
                                  "done": i + 1, "seconds": time.monotonic() - started}), flush=True)
        save(HERE / dataset / f"{cohort}_outcomes.json", {"cases": result, "created_at": stamp(),
            "features_sha256": sha256_file(source), "seconds": time.monotonic() - started})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "smoke", "freeze", "features", "outcomes"])
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--cohort", choices=["development", "confirmation"], default="development")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.stage, args.dataset, args.cohort)


if __name__ == "__main__":
    main()
