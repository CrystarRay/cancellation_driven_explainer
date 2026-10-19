"""Magnitude-matched lower-history rebinding and frozen-message comparator."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tarfile
import time

import numpy as np
import torch

from .experiment import _condition_times
from .history_prediction import _load, _probe
from .model import sha256_file
from .overlay import RetimedNeighborFinder
from .summarize import distribution_record
from .tgat_why import _save


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "explore_outputs/tgnn_mechanism_discovery"
PROTOCOL = BASE / "PREREG_TGAT_ORGANIZATION_MATCH.md"
SEED = 20261014
ORGANIZATIONS = ("original", "rebound", "joint_null")
CONDITIONS = ("outside_control", "crossing_outside", "crossing_inside", "inside_control")


def tensor_error(a, b):
    if a.shape != b.shape:
        return float("inf")
    if a.dtype == torch.bool:
        return float(not torch.equal(a, b))
    return float((a - b).abs().max().item()) if a.numel() else 0.0


def orders(mask, seed):
    valid = np.flatnonzero(~np.asarray(mask, dtype=bool))
    width = len(mask)
    if len(valid) < 3:
        return []
    total = min(64, math.factorial(len(valid)) - 1)
    rng = np.random.default_rng(seed)
    result, seen = [], {tuple(range(width))}
    candidates = [valid[::-1], np.roll(valid, 1), np.roll(valid, -1)]
    while len(result) < total:
        shuffled = candidates.pop(0) if candidates else rng.permutation(valid)
        value = np.arange(width)
        value[valid] = shuffled
        key = tuple(value.tolist())
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def native_run(frozen, probe, timestamp, organization="original", permutation=None, deleted=None):
    """Patch one lower candidate row, record both top roots, restore every hook."""
    model = frozen.model
    finder = RetimedNeighborFinder(frozen.neighbor_finder, {probe.retimed_event_id: timestamp},
                                  masked_event_ids=set() if deleted is None else {deleted})
    nodes, ids, times = finder.get_temporal_neighbor(
        [probe.target.source, probe.target.destination], [probe.target.timestamp] * 2,
        frozen.num_neighbors)
    side = 0 if probe.root_side == "source" else 1
    admitted = probe.retimed_event_id in ids[side]
    focal = probe.retimed_event_id if admitted else probe.displaced_event_id
    slot, = np.flatnonzero(ids[side] == focal)
    lower_events = finder.get_temporal_neighbor([int(nodes[side, slot])],
                                               [float(times[side, slot])], frozen.num_neighbors)[1][0]
    lower_count = 0
    packet, applied, local, top = None, None, None, []
    selected = 1 if side == 0 else 3

    def lower_pre(_module, args):
        nonlocal lower_count, packet, applied
        current = lower_count
        lower_count += 1
        if current != selected:
            return None
        src, src_t, seq, seq_t, seq_e, mask = args
        packet = {name: value[slot].detach().cpu().clone() for name, value in zip(
            ("src", "src_t", "seq", "seq_t", "seq_e", "mask"), args)}
        if admitted and organization != "original":
            order = np.asarray(permutation, dtype=np.int64)
            if organization == "inverse_content":
                order = np.argsort(order)
            index = torch.as_tensor(order, device=seq.device)
            seq, seq_t, seq_e, mask = (value.clone() for value in (seq, seq_t, seq_e, mask))
            if organization in ("rebound", "joint_null"):
                seq_t[slot] = seq_t[slot].index_select(0, index)
            if organization in ("inverse_content", "joint_null"):
                seq[slot] = seq[slot].index_select(0, index)
                seq_e[slot] = seq_e[slot].index_select(0, index)
            if organization == "joint_null":
                mask[slot] = mask[slot].index_select(0, index)
        applied = {name: value[slot].detach().cpu().clone() for name, value in zip(
            ("src", "src_t", "seq", "seq_t", "seq_e", "mask"),
            (src, src_t, seq, seq_t, seq_e, mask))}
        return src, src_t, seq, seq_t, seq_e, mask

    def lower_post(_module, _args, output):
        nonlocal local
        if lower_count - 1 == selected:
            local = output[0][slot].detach().cpu().clone()

    def top_pre(_module, args):
        top.append({name: value.detach().cpu().clone() for name, value in zip(
            ("src", "src_t", "seq", "seq_t", "seq_e", "mask"), args)})

    previous = model.ngh_finder
    handles = [model.attn_model_list[0].register_forward_pre_hook(lower_pre),
               model.attn_model_list[0].register_forward_hook(lower_post),
               model.attn_model_list[-1].register_forward_pre_hook(top_pre)]
    try:
        model.ngh_finder = finder
        with torch.no_grad():
            logit = model.get_prob(np.asarray([probe.target.source]), np.asarray([probe.target.destination]),
                                   np.asarray([probe.target.timestamp]), logit=True)
    finally:
        model.ngh_finder = previous
        for handle in handles:
            handle.remove()
    if lower_count != 4 or len(top) != 2 or packet is None or local is None:
        raise RuntimeError("Unexpected two-layer TGAT hook call structure")
    return {"logit": float(logit[0]), "packet": packet, "applied_packet": applied,
            "local": local, "top": top, "root_ids": ids.copy(), "slot": int(slot),
            "lower_event_ids": lower_events.tolist(), "admitted": bool(admitted)}


def frozen_logit(frozen, baseline, deleted=None):
    embeddings = []
    with torch.no_grad():
        for side, state in enumerate(baseline["top"]):
            args = [state[name].to(frozen.device) for name in
                    ("src", "src_t", "seq", "seq_t", "seq_e", "mask")]
            if deleted is not None:
                args[-1] = args[-1] | torch.as_tensor(
                    baseline["root_ids"][side:side + 1] == deleted, device=frozen.device)
            embeddings.append(frozen.model.attn_model_list[-1](*args)[0])
        return float(frozen.model.affinity_score(*embeddings).reshape(-1)[0])


def lower_batch(frozen, packet, permutations):
    count = len(permutations)
    args = {name: value.unsqueeze(0).repeat(count, *([1] * value.ndim)).to(frozen.device)
            for name, value in packet.items()}
    for index, permutation in enumerate(permutations):
        args["seq_t"][index] = args["seq_t"][index, permutation]
    with torch.no_grad():
        result = frozen.model.attn_model_list[0](*[args[name] for name in
            ("src", "src_t", "seq", "seq_t", "seq_e", "mask")])[0]
    return result.detach().cpu()


def gap_vectors(frozen, outside, inside, local):
    side = 0 if outside["probe_side"] == "source" else 1
    a, x = outside["top"][side], inside["top"][side]
    token_a = torch.cat([a[name][0, outside["slot"]] for name in ("seq", "seq_e", "seq_t")]).double()
    token_x = torch.cat([local, x["seq_e"][0, inside["slot"]],
                         x["seq_t"][0, inside["slot"]]]).double()
    layer = frozen.model.attn_model_list[-1].multi_head_target
    # Recompute outside attention directly; no logits, gradients or outcomes enter matching.
    with torch.no_grad():
        attention = frozen.model.attn_model_list[-1](*[a[name].to(frozen.device) for name in
            ("src", "src_t", "seq", "seq_t", "seq_e", "mask")])[1].cpu()
    weights = attention[:, 0, outside["slot"]].double() if attention.ndim == 3 else attention[:, outside["slot"]].double()
    value = layer.w_vs.weight.detach().cpu().double() @ (token_x - token_a)
    key = layer.w_ks.weight.detach().cpu().double() @ (token_x - token_a)
    weighted = (value.reshape(layer.n_head, layer.d_v) * weights[:, None]).reshape(-1)
    return {"value": value.numpy(), "weighted_value": weighted.numpy(), "key": key.numpy()}


def match_metrics(reference, candidate):
    error = {name: abs(float(np.linalg.norm(candidate[name]) / max(np.linalg.norm(value), 1e-12)) - 1)
             for name, value in reference.items()}
    a, b = reference["weighted_value"], candidate["weighted_value"]
    relative_change = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12))
    direction = float(np.linalg.norm(a / max(np.linalg.norm(a), 1e-12)
                                     - b / max(np.linalg.norm(b), 1e-12)))
    return {"relative_norm_errors": error, "maximum_norm_error": max(error.values()),
            "relative_weighted_vector_change": relative_change, "direction_change": direction}


def prepare(dataset):
    config, _, frozen = _load(dataset)
    source_path = BASE / f"results/{dataset}_history_prediction_selection.json"
    source = json.loads(source_path.read_text())
    rows = []
    for stored in source["selected"]:
        probe = _probe(stored)
        runs = {name: native_run(frozen, probe, timestamp)
                for name, timestamp in _condition_times(probe).items()}
        outside, inside = runs["crossing_outside"], runs["crossing_inside"]
        side = 0 if probe.root_side == "source" else 1
        if (not np.array_equal(runs["outside_control"]["root_ids"], outside["root_ids"])
                or not np.array_equal(runs["inside_control"]["root_ids"], inside["root_ids"])
                or not np.array_equal(outside["root_ids"][1 - side], inside["root_ids"][1 - side])
                or set(inside["root_ids"][side]) - set(outside["root_ids"][side]) != {probe.retimed_event_id}
                or set(outside["root_ids"][side]) - set(inside["root_ids"][side]) != {probe.displaced_event_id}):
            raise RuntimeError("Frozen probe violates one-root crossing/time controls")
        steps = np.diff(list(_condition_times(probe).values()))
        if not np.all(steps == steps[0]):
            raise RuntimeError("Unequal retiming amplitudes")
        outside["probe_side"] = probe.root_side
        boundary = {probe.retimed_event_id, probe.displaced_event_id}
        lower_ids = set().union(*(set(run["lower_event_ids"]) for run in runs.values())) - {0}
        panel = sorted(int(value) for value in
                       ((set(outside["root_ids"].ravel()) & set(inside["root_ids"].ravel()))
                        - boundary - lower_ids - {0}))
        row = {"probe": stored, "eligible": False, "panel_event_ids": panel,
               "excluded_lower_event_ids": sorted(lower_ids), "candidates": []}
        permutations = orders(inside["packet"]["mask"].numpy(), SEED + probe.target.event_id)
        if len(panel) < 3 or not permutations:
            row["reason"] = "fewer than 3 safe readout events or 3 valid history slots"
            rows.append(row)
            continue
        locals_ = lower_batch(frozen, inside["packet"], [np.arange(frozen.num_neighbors), *permutations])
        batch_error = tensor_error(locals_[0], inside["local"])
        if batch_error > 1e-5:
            raise RuntimeError(f"Batched lower representation mismatch: {batch_error}")
        original_gap = gap_vectors(frozen, outside, inside, inside["local"])
        candidates = []
        for index, (permutation, local) in enumerate(zip(permutations, locals_[1:])):
            metrics = match_metrics(original_gap, gap_vectors(frozen, outside, inside, local))
            moved = int(np.sum(permutation != np.arange(frozen.num_neighbors)))
            valid_count = int((~inside["packet"]["mask"]).sum())
            valid = (metrics["maximum_norm_error"] <= .02
                     and metrics["relative_weighted_vector_change"] >= .05
                     and moved >= math.ceil(valid_count / 2))
            row["candidates"].append({"index": index, "permutation": permutation.tolist(),
                                      "moved_slots": moved, "admissible": bool(valid), **metrics})
            if valid:
                candidates.append((metrics["direction_change"], -index, index))
        row["batch_identity_error"] = batch_error
        if not candidates:
            row["reason"] = "no active permutation within all three 2% norm calipers"
            rows.append(row)
            continue
        chosen = max(candidates)[2]
        permutation = permutations[chosen]
        applications = {}
        gates = []
        for name in ("crossing_inside", "inside_control"):
            applied = native_run(frozen, probe, _condition_times(probe)[name], "rebound", permutation)
            original = runs[name]
            reference = gap_vectors(frozen, outside, original, original["local"])
            rebound = gap_vectors(frozen, outside, applied, applied["local"])
            metrics = match_metrics(reference, rebound)
            if name == "crossing_inside":
                reapply_error = tensor_error(applied["local"], locals_[chosen + 1])
                if reapply_error > 1e-5:
                    raise RuntimeError(f"Selected representation reapplication error: {reapply_error}")
                row["selected_reapplication_error"] = reapply_error
            applications[name] = {**metrics, "original_gap_vectors": {
                key: value.tolist() for key, value in reference.items()},
                "rebound_gap_vectors": {key: value.tolist() for key, value in rebound.items()}}
            gates.append(metrics["maximum_norm_error"] <= .02)
        row.update({"permutation": permutation.tolist(), "chosen_index": chosen,
                    "matching": applications, "eligible": bool(all(gates))})
        if not row["eligible"]:
            row["reason"] = "native reapplication or inside time-control caliper failed"
        rows.append(row)
    files = [*sorted((ROOT / "src/sampling_cliff").glob("*.py")),
             *sorted((ROOT / "tests").glob("*.py")), *sorted((ROOT / "vendor").rglob("*.py")),
             PROTOCOL, ROOT / f"configs/{dataset}_full_panel.yaml", source_path]
    for key in ("events", "node_features", "edge_features", "checkpoint"):
        files.append(ROOT / config["paths"][key])
    provenance = {str(path.relative_to(ROOT)): sha256_file(path) for path in files}
    output = BASE / f"results/{dataset}_organization_match_selection.json"
    with tarfile.open(str(output) + ".sources.tar.gz", "w:gz") as archive:
        for path in files:
            if path.suffix not in (".npy", ".csv", ".pth"):
                archive.add(path, arcname=str(path.relative_to(ROOT)))
    result = {"dataset": dataset, "provenance": provenance,
              "eligible_count": sum(row["eligible"] for row in rows), "cases": rows}
    _save(output, result)
    print(json.dumps({"dataset": dataset, "eligible_count": result["eligible_count"], "screened": len(rows)}), flush=True)


def lock_selection():
    path = BASE / "results/tgat_organization_match_lock.json"
    if path.exists():
        raise RuntimeError("Do not overwrite the organization selection lock")
    datasets = {}
    for dataset in ("wikipedia", "reddit"):
        selection = BASE / f"results/{dataset}_organization_match_selection.json"
        rows = json.loads(selection.read_text())
        datasets[dataset] = {"selection_sha256": sha256_file(selection),
                             "eligible_targets": [row["probe"]["target"]["event_id"]
                                                  for row in rows["cases"] if row["eligible"]]}
    _save(path, {"protocol_sha256": sha256_file(PROTOCOL), "datasets": datasets})


def interaction_metrics(effects, panel):
    vectors = {org: {condition: np.asarray([effects[org][condition][str(key)] for key in panel])
                     for condition in CONDITIONS} for org in ORGANIZATIONS}
    pairs = {"outside_control": ("outside_control", "crossing_outside"),
             "crossing": ("crossing_outside", "crossing_inside"),
             "inside_control": ("crossing_inside", "inside_control")}
    result = {"organizations": {}, "interactions": {}}
    changes = {}
    for org, conditions in vectors.items():
        changes[org] = {name: conditions[right] - conditions[left] for name, (left, right) in pairs.items()}
        distances = {name: float(np.abs(conditions[right] - conditions[left]).sum() /
                     max(np.abs(conditions[right]).sum() + np.abs(conditions[left]).sum(), 1e-12))
                     for name, (left, right) in pairs.items()}
        result["organizations"][org] = {"nl1": distances, "nl1_excess": distances["crossing"]
            - max(distances["outside_control"], distances["inside_control"])}
    for org in ("rebound", "joint_null"):
        raw = {name: changes[org][name] - changes["original"][name] for name in pairs}
        sizes = {name: float(np.abs(value).mean()) for name, value in raw.items()}
        result["interactions"][org] = {"vectors": {name: value.tolist() for name, value in raw.items()},
            "mean_absolute": sizes, "signed_means": {name: float(value.mean()) for name, value in raw.items()},
            "effect": sizes["crossing"] - max(sizes["outside_control"], sizes["inside_control"])}
    return result


def case_outcomes(frozen, selected):
    probe = _probe(selected["probe"])
    permutation = selected["permutation"]
    panel = selected["panel_event_ids"]
    full = {org: {} for org in ORGANIZATIONS}
    frozen_effects = {org: {} for org in ORGANIZATIONS}
    baselines = {org: {} for org in ORGANIZATIONS}
    maximum = {name: 0.0 for name in ("native_identity", "frozen_baseline", "safe_packet",
                                    "joint_null", "inverse_equivalence", "unaffected_top_inputs")}
    native_matches = {}
    for condition, timestamp in _condition_times(probe).items():
        original = native_run(frozen, probe, timestamp)
        ordinary = frozen.logit(probe.target, neighbor_finder=RetimedNeighborFinder(
            frozen.neighbor_finder, {probe.retimed_event_id: timestamp}))
        maximum["native_identity"] = max(maximum["native_identity"], abs(original["logit"] - ordinary))
        runs = {"original": original}
        for org in ("rebound", "joint_null", "inverse_content"):
            runs[org] = (native_run(frozen, probe, timestamp, org, permutation)
                         if original["admitted"] else original)
        maximum["joint_null"] = max(maximum["joint_null"], abs(runs["joint_null"]["logit"] - ordinary),
                                    tensor_error(runs["joint_null"]["local"], original["local"]))
        maximum["inverse_equivalence"] = max(maximum["inverse_equivalence"],
            abs(runs["inverse_content"]["logit"] - runs["rebound"]["logit"]),
            tensor_error(runs["inverse_content"]["local"], runs["rebound"]["local"]))
        for org in ORGANIZATIONS:
            baseline = runs[org]
            replay_baseline = frozen_logit(frozen, baseline)
            maximum["frozen_baseline"] = max(maximum["frozen_baseline"], abs(replay_baseline - baseline["logit"]))
            baselines[org][condition] = {"full": baseline["logit"], "frozen": replay_baseline}
            full[org][condition], frozen_effects[org][condition] = {}, {}
            for side in (0, 1):
                for name in ("src", "src_t", "seq_e", "seq_t", "mask", "seq"):
                    a, b = original["top"][side][name], baseline["top"][side][name]
                    if name == "seq" and side == (0 if probe.root_side == "source" else 1):
                        a, b = a.clone(), b.clone()
                        a[:, original["slot"]] = 0
                        b[:, baseline["slot"]] = 0
                    maximum["unaffected_top_inputs"] = max(maximum["unaffected_top_inputs"], tensor_error(a, b))
        for event_id in panel:
            deleted_original = native_run(frozen, probe, timestamp, deleted=event_id)
            deleted = {"original": deleted_original}
            for org in ("rebound", "joint_null", "inverse_content"):
                deleted[org] = (native_run(frozen, probe, timestamp, org, permutation, event_id)
                                if original["admitted"] else deleted_original)
            for name in ("src", "src_t", "seq", "seq_t", "seq_e", "mask"):
                maximum["safe_packet"] = max(maximum["safe_packet"], tensor_error(
                    original["packet"][name], deleted_original["packet"][name]))
            maximum["joint_null"] = max(maximum["joint_null"],
                abs(deleted["joint_null"]["logit"] - deleted_original["logit"]),
                tensor_error(deleted["joint_null"]["local"], deleted_original["local"]))
            maximum["inverse_equivalence"] = max(maximum["inverse_equivalence"],
                abs(deleted["inverse_content"]["logit"] - deleted["rebound"]["logit"]),
                tensor_error(deleted["inverse_content"]["local"], deleted["rebound"]["local"]))
            for org in ORGANIZATIONS:
                full[org][condition][str(event_id)] = runs[org]["logit"] - deleted[org]["logit"]
                frozen_effects[org][condition][str(event_id)] = (
                    baselines[org][condition]["frozen"] - frozen_logit(frozen, runs[org], event_id))
        native_matches[condition] = {"root_ids": original["root_ids"].tolist(),
                                     "lower_ids": original["lower_event_ids"]}
    for name, error in maximum.items():
        bound = 1e-6 if name in ("native_identity", "frozen_baseline") else 1e-5
        if error > bound:
            raise RuntimeError(f"Validity gate {name} failed: {error} > {bound}")
    full_metrics, replay_metrics = (interaction_metrics(value, panel) for value in (full, frozen_effects))
    residual = {name: (np.asarray(full_metrics["interactions"]["rebound"]["vectors"][name])
                      - replay_metrics["interactions"]["rebound"]["vectors"][name]).tolist()
                for name in ("crossing", "outside_control", "inside_control")}
    return {"target_event_id": probe.target.event_id, "probe": probe.to_dict(), "permutation": permutation,
            "panel_event_ids": panel, "baselines": baselines, "full_effects": full,
            "frozen_effects": frozen_effects, "full_metrics": full_metrics,
            "frozen_metrics": replay_metrics, "residual_interaction_vectors": residual,
            "maximum_errors": maximum, "sampler": native_matches}


def evaluate(dataset, smoke):
    lock_path = BASE / "results/tgat_organization_match_lock.json"
    lock = json.loads(lock_path.read_text())
    source_path = BASE / f"results/{dataset}_organization_match_selection.json"
    if lock["datasets"][dataset]["selection_sha256"] != sha256_file(source_path):
        raise RuntimeError("Selection changed after lock")
    selected = json.loads(source_path.read_text())
    for path, digest in selected["provenance"].items():
        if sha256_file(ROOT / path) != digest:
            raise RuntimeError(f"Changed source/input: {path}")
    _, _, frozen = _load(dataset)
    rows = [row for row in selected["cases"] if row["eligible"]]
    if smoke:
        rows = rows[:2]
    suffix = "smoke2" if smoke else "full"
    output = BASE / f"results/{dataset}_organization_match_{suffix}.json"
    result = {"dataset": dataset, "lock_sha256": sha256_file(lock_path), "cases": []}
    started = time.monotonic()
    for index, row in enumerate(rows):
        result["cases"].append(case_outcomes(frozen, row))
        _save(str(output) + ".progress.json", result)
        if (index + 1) % 10 == 0:
            print(json.dumps({"dataset": dataset, "completed": index + 1,
                              "eligible": len(rows), "seconds": time.monotonic() - started}), flush=True)
    result["elapsed_seconds"] = time.monotonic() - started
    _save(output, result)


def analyze():
    result = {"datasets": {}}
    for dataset in ("wikipedia", "reddit"):
        full_path = BASE / f"results/{dataset}_organization_match_full.json"
        source = json.loads(full_path.read_text())
        smoke = json.loads((BASE / f"results/{dataset}_organization_match_smoke2.json").read_text())
        cases = source["cases"]
        if cases[:2] != smoke["cases"]:
            raise RuntimeError("Smoke/full repeated cases differ")
        values = {name: [row[f"{name}_metrics"]["interactions"]["rebound"]["effect"] for row in cases]
                  for name in ("full", "frozen")}
        difference = [a - b for a, b in zip(values["full"], values["frozen"])]
        record = {"case_count": len(cases), "source_sha256": sha256_file(full_path),
                  "full": distribution_record(values["full"], SEED),
                  "frozen": distribution_record(values["frozen"], SEED),
                  "full_minus_frozen": distribution_record(difference, SEED),
                  "full_effect_gt_01_count": sum(value > .01 for value in values["full"]),
                  "full_greater_than_frozen_count": sum(value > 0 for value in difference),
                  "joint_null_maximum_effect": max((abs(row["full_metrics"]["interactions"]["joint_null"]["effect"])
                                                    for row in cases), default=0),
                  "maximum_errors": {name: max((row["maximum_errors"][name] for row in cases), default=0)
                                     for name in (cases[0]["maximum_errors"] if cases else [])}}
        record["organization_gate"] = bool(len(cases) >= 30 and record["full"]["median"] >= .01
            and record["full"]["median_bootstrap_95_interval"][0] > 0
            and record["full_effect_gt_01_count"] / len(cases) >= .60)
        record["cross_layer_amplification_gate"] = bool(record["organization_gate"]
            and record["full_minus_frozen"]["median"] >= .005
            and record["full_minus_frozen"]["median_bootstrap_95_interval"][0] > 0)
        result["datasets"][dataset] = record
    result["replicated_organization_candidate"] = all(row["organization_gate"] for row in result["datasets"].values())
    result["replicated_amplification_candidate"] = all(row["cross_layer_amplification_gate"] for row in result["datasets"].values())
    _save(BASE / "results/tgat_organization_match_analysis.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "lock", "evaluate", "analyze"))
    parser.add_argument("--dataset", choices=("wikipedia", "reddit"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.dataset)
    elif args.stage == "lock":
        lock_selection()
    elif args.stage == "evaluate":
        evaluate(args.dataset, args.smoke)
    else:
        analyze()


if __name__ == "__main__":
    main()
