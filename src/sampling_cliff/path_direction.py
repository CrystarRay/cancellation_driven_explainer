"""Signed local-history paths: prospective forecasts and directed interventions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time

import numpy as np
import torch

from .experiment import _condition_times
from .history_prediction import _load, _probe
from .model import sha256_file
from .organization_match import gap_vectors, lower_batch, match_metrics, orders, tensor_error
from .overlay import RetimedNeighborFinder
from .selection import select_boundary_probes
from .tgat_why import _save


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "explore_outputs/tgnn_mechanism_discovery"
PROTOCOL = BASE / "PREREG_TGAT_PATH_DIRECTION.md"
SEED, TOL = 20261014, .01
NAMES = ("src", "src_t", "seq", "seq_t", "seq_e", "mask")
TIMES = ("outside_control", "crossing_outside", "crossing_inside", "inside_control")


def _groups(finder, probe, k):
    nodes, ids, times = finder.get_temporal_neighbor(
        [probe.target.source, probe.target.destination], [probe.target.timestamp] * 2, k)
    specs = [([probe.target.source], [probe.target.timestamp]), (nodes[0], times[0]),
             ([probe.target.destination], [probe.target.timestamp]), (nodes[1], times[1])]
    lower_ids = [finder.get_temporal_neighbor(n, t, k)[1].copy() for n, t in specs]
    return ids, specs, lower_ids


def capture(frozen, probe, timestamp, organization="original", permutation=None,
            deleted=None, reference=None, restore=None):
    """Native forward with event-ID-coherent history rebinding and narrow restores."""
    model = frozen.model
    finder = RetimedNeighborFinder(frozen.neighbor_finder, {probe.retimed_event_id: timestamp},
                                  masked_event_ids=set() if deleted is None else {deleted})
    root_ids, specs, lower_ids = _groups(finder, probe, frozen.num_neighbors)
    side = 0 if probe.root_side == "source" else 1
    focal_group = side * 2 + 1
    matches = np.flatnonzero(root_ids[side] == probe.retimed_event_id)
    focal_row = int(matches[0]) if len(matches) else None
    lower, top = [], []
    lower_count, top_count, value_count = 0, 0, 0

    def lower_pre(_module, args):
        nonlocal lower_count
        group = lower_count
        lower_count += 1
        values = list(args)
        ids = lower_ids[group].copy()
        if group == focal_group and focal_row is not None and organization != "original":
            if reference is None:
                raise ValueError("Coherent rebinding requires the original baseline packet")
            base_row, = np.flatnonzero(reference["root_ids"][side] == probe.retimed_event_id)
            base_ids = reference["lower"][group]["ids"][base_row]
            base_packet = reference["lower"][group]["packet"]
            order = np.asarray(permutation)
            if organization == "rebound":
                assignment = {int(event): base_packet["seq_t"][base_row, order[index]]
                              for index, event in enumerate(base_ids) if event}
                values[3] = values[3].clone()
                for slot, event in enumerate(ids[focal_row]):
                    if event:
                        values[3][focal_row, slot] = assignment[int(event)].to(values[3].device)
            elif organization == "joint_null":
                present = {int(event): index for index, event in enumerate(ids[focal_row]) if event}
                surviving = [present[int(event)] for event in base_ids[order] if int(event) in present]
                padding = list(np.flatnonzero(ids[focal_row] == 0))
                current_order = np.asarray(surviving + padding)
                if len(current_order) != frozen.num_neighbors:
                    raise RuntimeError("Coherent joint permutation lost or duplicated an event")
                for index in (2, 3, 4, 5):
                    values[index] = values[index].clone()
                    values[index][focal_row] = values[index][focal_row, current_order]
                ids[focal_row] = ids[focal_row, current_order]
            else:
                raise ValueError(organization)
        lower.append({"ids": ids, "cutoffs": np.asarray(specs[group][1]).tolist(),
                      "packet": {name: value.detach().cpu().clone() for name, value in zip(NAMES, values)}})
        return tuple(values)

    def lower_post(_module, _args, output):
        index = lower_count - 1
        lower[index]["local"] = output[0].detach().cpu().clone()
        batch = output[0].shape[0]
        lower[index]["attention"] = output[1].detach().cpu().reshape(
            frozen.model.n_head, batch, frozen.num_neighbors).clone()

    def top_pre(_module, args):
        nonlocal top_count
        index = top_count
        top_count += 1
        values = list(args)
        if restore == "root":
            values[0] = reference["top"][index]["src"].to(values[0].device)
        top.append({name: value.detach().cpu().clone() for name, value in zip(NAMES, values)})
        return tuple(values)

    def top_post(_module, _args, output):
        top[top_count - 1]["attention"] = output[1].detach().cpu().clone()

    def value_pre(_module, args):
        nonlocal value_count
        index = value_count
        value_count += 1
        value = args[0].clone()
        mapping = {int(event): slot for slot, event in enumerate(reference["root_ids"][index]) if event}
        width = reference["top"][index]["seq"].shape[-1]
        for slot, event in enumerate(root_ids[index]):
            if event:
                value[:, slot, :width] = reference["top"][index]["seq"][:, mapping[int(event)]].to(value.device)
        return (value,)

    previous = model.ngh_finder
    handles = [model.attn_model_list[0].register_forward_pre_hook(lower_pre),
               model.attn_model_list[0].register_forward_hook(lower_post),
               model.attn_model_list[-1].register_forward_pre_hook(top_pre),
               model.attn_model_list[-1].register_forward_hook(top_post)]
    if restore == "value":
        handles.append(model.attn_model_list[-1].multi_head_target.w_vs.register_forward_pre_hook(value_pre))
    try:
        model.ngh_finder = finder
        with torch.no_grad():
            logit = model.get_prob(np.asarray([probe.target.source]), np.asarray([probe.target.destination]),
                                   np.asarray([probe.target.timestamp]), logit=True)
    finally:
        model.ngh_finder = previous
        for handle in handles:
            handle.remove()
    if lower_count != 4 or top_count != 2 or (restore == "value" and value_count != 2):
        raise RuntimeError("Unexpected native hook invocation counts")
    return {"logit": float(logit[0]), "lower": lower, "top": top, "root_ids": root_ids,
            "target_time": probe.target.timestamp}


def padding(frozen, timestamp):
    with torch.no_grad():
        if not hasattr(frozen, "_path_padding_history"):
            frozen._path_padding_history = frozen.model.tem_conv(np.asarray([0]), np.asarray([0.]), 1)[0].detach()
        lag = frozen.model.time_encoder(torch.tensor([[timestamp]], dtype=torch.float32, device=frozen.device))[0, 0]
    return frozen._path_padding_history, frozen.model.edge_raw_embed[0], lag


def top_score(frozen, baseline, deleted=None, changed=None, gradients=False):
    """Separate root, neighbor-Key and neighbor-Value leaves, using native decoder."""
    leaves, embeddings = [], []
    context = torch.enable_grad() if gradients else torch.no_grad()
    with context:
        for side, state in enumerate(baseline["top"]):
            src = (state["src"] if changed is None else changed[side * 2]).to(frozen.device).clone()
            seq = (state["seq"] if changed is None else changed[side * 2 + 1].unsqueeze(0)).to(frozen.device).clone()
            edge, lag, mask = (state[key].to(frozen.device).clone() for key in ("seq_e", "seq_t", "mask"))
            if deleted is not None:
                removed = np.flatnonzero(baseline["root_ids"][side] == deleted)
                if len(removed):
                    null_h, null_e, null_t = padding(frozen, baseline["target_time"])
                    seq[:, removed] = null_h
                    edge[:, removed] = null_e
                    lag[:, removed] = null_t
                    mask[:, removed] = True
            src = src.detach().requires_grad_(gradients)
            key_seq = seq.detach().clone().requires_grad_(gradients)
            value_seq = seq.detach().clone().requires_grad_(gradients)
            leaves.extend([src, key_seq, value_seq])
            query = torch.cat([src.unsqueeze(1), torch.zeros_like(src.unsqueeze(1)),
                               state["src_t"].to(frozen.device)], dim=-1)
            key = torch.cat([key_seq, edge, lag], dim=-1)
            value = torch.cat([value_seq, edge, lag], dim=-1)
            layer = frozen.model.attn_model_list[-1]
            output = layer.multi_head_target(query, key, value, mask=mask.unsqueeze(1))[0]
            embeddings.append(layer.merger(output.squeeze(1), src))
        score = frozen.model.affinity_score(*embeddings).reshape(-1)[0]
        derivatives = torch.autograd.grad(score, leaves) if gradients else None
    return float(score.detach()), ([value.detach().cpu() for value in derivatives] if gradients else None)


def local_changes(frozen, baseline, panel):
    """Local one-layer masks only. Full masked-query scores are not computed."""
    changes = {event: [torch.zeros_like(group["local"]) for group in baseline["lower"]] for event in panel}
    jobs = []
    for event in panel:
        for group_index, group in enumerate(baseline["lower"]):
            for row in np.flatnonzero(np.any(group["ids"] == event, axis=1)):
                packet = {name: value[row].clone() for name, value in group["packet"].items()}
                keep = np.flatnonzero((group["ids"][row] != 0) & (group["ids"][row] != event))
                n = len(keep)
                cutoff = group["cutoffs"][row]
                with torch.no_grad():
                    null_time = frozen.model.time_encoder(torch.tensor(
                        [[cutoff]], dtype=torch.float32, device=frozen.device))[0, 0].cpu()
                for name, filler in (("seq", frozen.model.node_raw_embed[0].cpu()),
                                     ("seq_e", frozen.model.edge_raw_embed[0].cpu()), ("seq_t", null_time)):
                    original = packet[name].clone()
                    packet[name][:n] = original[keep]
                    packet[name][n:] = filler
                packet["mask"][:] = True
                packet["mask"][:n] = False
                jobs.append((event, group_index, int(row), packet))
    if jobs:
        with torch.no_grad():
            args = [torch.stack([job[3][name] for job in jobs]).to(frozen.device) for name in NAMES]
            outputs = frozen.model.attn_model_list[0](*args)[0].detach().cpu()
        for output, (event, group_index, row, _packet) in zip(outputs, jobs):
            changes[event][group_index][row] = baseline["lower"][group_index]["local"][row] - output
    return changes


def forecast(frozen, baseline, panel):
    errors = {"baseline_replay": abs(top_score(frozen, baseline)[0] - baseline["logit"])}
    if errors["baseline_replay"] > 1e-6:
        raise RuntimeError(f"Baseline split Key/Value replay failed: {errors}")
    deltas = local_changes(frozen, baseline, panel)
    predictions = {}
    for event in panel:
        fixed, gradients = top_score(frozen, baseline, event, gradients=True)
        terms, exposure, count = {}, 0., 0
        for side in (0, 1):
            root_delta, neighbor_delta = deltas[event][side * 2:side * 2 + 2]
            root_gradient, key_gradient, value_gradient = gradients[side * 3:side * 3 + 3]
            prefix = "source" if side == 0 else "destination"
            count += int(np.any(baseline["lower"][side * 2]["ids"] == event))
            if torch.any(root_delta):
                terms[f"{prefix}/root/root"] = float((root_gradient * root_delta).sum())
            group = baseline["lower"][side * 2 + 1]
            for row, edge_id in enumerate(baseline["root_ids"][side]):
                if not edge_id or edge_id == event:
                    continue
                where = np.flatnonzero(group["ids"][row] == event)
                count += int(len(where) > 0)
                exposure += (float(group["attention"][:, row, where].mean())
                             * float(baseline["top"][side]["attention"][:, row].mean())) if len(where) else 0.
                if torch.any(neighbor_delta[row]):
                    terms[f"{prefix}/{int(edge_id)}/key"] = float((key_gradient[0, row] * neighbor_delta[row]).sum())
                    terms[f"{prefix}/{int(edge_id)}/value"] = float((value_gradient[0, row] * neighbor_delta[row]).sum())
        total = sum(terms.values())
        value_term = sum(value for key, value in terms.items() if key.endswith("/value"))
        root_term = sum(value for key, value in terms.items() if key.endswith("/root"))
        direct = baseline["logit"] - fixed
        predictions[str(event)] = {"frozen": direct, "all": direct + total,
            "value_only": direct + value_term, "no_value": direct + total - value_term,
            "history": total, "value": value_term, "root": root_term, "terms": terms,
            "path_count": count, "attention_exposure": exposure}
    return {"events": predictions, "errors": errors}, deltas


def cross_forecast(predictions, panel, target_id):
    result = {}
    outside, inside = (predictions[name]["events"] for name in ("crossing_outside", "crossing_inside"))
    for event in panel:
        key = str(event)
        a, b = outside[key], inside[key]
        terms = {path: b["terms"].get(path, 0.) - a["terms"].get(path, 0.)
                 for path in sorted(set(a["terms"]) | set(b["terms"]))}
        budget = sum(abs(value) for value in terms.values())
        seed_bytes = hashlib.sha256(f"{SEED}:{target_id}:{event}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
        scrambled = float(np.dot(rng.choice([-1., 1.], size=len(terms)), np.abs(list(terms.values()))))
        result[key] = {name: b[name] - a[name] for name in ("all", "frozen", "value_only", "no_value", "history")}
        result[key].update({"terms": terms, "coherence": abs(sum(terms.values())) / max(budget, 1e-12),
                           "budget": budget, "scrambled_history": scrambled,
                           "importance": abs(b["all"]) - abs(a["all"]),
                           "count_change": b["path_count"] - a["path_count"],
                           "exposure_change": b["attention_exposure"] - a["attention_exposure"]})
    return result


def as_packet(run, probe):
    side = 0 if probe.root_side == "source" else 1
    event = probe.retimed_event_id if probe.retimed_event_id in run["root_ids"][side] else probe.displaced_event_id
    slot, = np.flatnonzero(run["root_ids"][side] == event)
    group = run["lower"][side * 2 + 1]
    return {"probe_side": probe.root_side, "slot": int(slot), "top": run["top"],
            "local": group["local"][slot],
            "packet": {name: value[slot] for name, value in group["packet"].items()}}


def plan_case(frozen, probe):
    baselines = {name: capture(frozen, probe, timestamp) for name, timestamp in _condition_times(probe).items()}
    outside, inside = baselines["crossing_outside"], baselines["crossing_inside"]
    side = 0 if probe.root_side == "source" else 1
    if (not np.array_equal(baselines["outside_control"]["root_ids"], outside["root_ids"])
            or not np.array_equal(baselines["inside_control"]["root_ids"], inside["root_ids"])
            or not np.array_equal(outside["root_ids"][1-side], inside["root_ids"][1-side])):
        raise RuntimeError("Time control or opposite root changed membership")
    if (set(inside["root_ids"][side]) - set(outside["root_ids"][side]) != {probe.retimed_event_id}
            or set(outside["root_ids"][side]) - set(inside["root_ids"][side]) != {probe.displaced_event_id}):
        raise RuntimeError("Not a one-event crossing")
    steps = np.diff(list(_condition_times(probe).values()))
    if not np.all(steps == steps[0]):
        raise RuntimeError("Retiming steps differ")
    fields = {name: set(run["root_ids"].ravel()) | set().union(
        *(set(group["ids"].ravel()) for group in run["lower"])) for name, run in baselines.items()}
    retained = (fields["crossing_outside"] & fields["crossing_inside"]) - {0, probe.retimed_event_id, probe.displaced_event_id}
    root_retained = set(outside["root_ids"].ravel()) & set(inside["root_ids"].ravel()) & retained
    ancestors = set()
    for run in baselines.values():
        packet = as_packet(run, probe)
        ancestors.update(run["lower"][side * 2 + 1]["ids"][packet["slot"]].tolist())
    ancestor_readouts = ancestors & retained
    panel = sorted(int(value) for value in root_retained | ancestor_readouts)
    diagnostic = sorted(int(value) for value in ancestor_readouts)[:2]
    diagnostic += [value for value in panel if value not in diagnostic][:3]
    predictions, baseline_errors = {}, {}
    for name, baseline in baselines.items():
        finder = RetimedNeighborFinder(frozen.neighbor_finder,
                                      {probe.retimed_event_id: _condition_times(probe)[name]})
        baseline_errors[name] = abs(baseline["logit"] - frozen.logit(probe.target, neighbor_finder=finder))
        if baseline_errors[name] > 1e-6:
            raise RuntimeError("Native recording changes baseline")
        predictions[name] = forecast(frozen, baseline, panel)[0]
    cross = cross_forecast(predictions, panel, probe.target.event_id)
    strata = {str(event): {"ancestor": event in ancestor_readouts, "root": event in root_retained,
                           "deep_only": event not in root_retained,
                           "shared": max(predictions[name]["events"][str(event)]["path_count"]
                                         for name in TIMES) >= 2} for event in panel}
    result = {"probe": probe.to_dict(), "panel": panel, "diagnostic_ids": diagnostic,
              "strata": strata, "predictions": predictions, "cross": cross,
              "baseline_errors": baseline_errors, "baseline_logits": {
                  name: run["logit"] for name, run in baselines.items()}, "intervention": None}
    original_x, outside_a = as_packet(inside, probe), as_packet(outside, probe)
    candidates = orders(original_x["packet"]["mask"].numpy(), SEED + probe.target.event_id)
    diagnostics, eligible = [], []
    if candidates:
        locals_ = lower_batch(frozen, original_x["packet"], candidates)
        ref_gap = gap_vectors(frozen, outside_a, original_x, original_x["local"])
        valid_n = int((~original_x["packet"]["mask"]).sum())
        for index, (permutation, local) in enumerate(zip(candidates, locals_)):
            values = match_metrics(ref_gap, gap_vectors(frozen, outside_a, original_x, local))
            moved = int(np.sum(permutation != np.arange(frozen.num_neighbors)))
            valid = values["maximum_norm_error"] <= .02 and values["relative_weighted_vector_change"] >= .05 and moved >= (valid_n + 1) // 2
            diagnostics.append({"index": index, "permutation": permutation.tolist(), "valid": bool(valid), **values})
            if valid:
                eligible.append((values["direction_change"], -index, index))
    tested, options = [], []
    for _direction, _tie, index in sorted(eligible, reverse=True):
        permutation = candidates[index]
        runs, matches = {}, {}
        for name in ("crossing_inside", "inside_control"):
            original = as_packet(baselines[name], probe)
            runs[name] = capture(frozen, probe, _condition_times(probe)[name], "rebound", permutation,
                                 reference=baselines[name])
            modified = as_packet(runs[name], probe)
            ref = gap_vectors(frozen, outside_a, original, original["local"])
            new = gap_vectors(frozen, outside_a, modified, modified["local"])
            matches[name] = {**match_metrics(ref, new),
                             "original_norms": {key: float(np.linalg.norm(value)) for key, value in ref.items()},
                             "rebound_norms": {key: float(np.linalg.norm(value)) for key, value in new.items()}}
        if any(match["maximum_norm_error"] > .02 for match in matches.values()):
            continue
        candidate_pred = forecast(frozen, runs["crossing_inside"], panel)[0]
        scores = []
        for event in panel:
            key = str(event)
            previous = cross[key]["history"]
            after = (candidate_pred["events"][key]["history"]
                     - predictions["crossing_outside"]["events"][key]["history"])
            flip = previous * after < 0 and min(abs(previous), abs(after)) >= TOL
            strength = min(abs(previous), abs(after)) if flip else 0.
            score = {"event_id": event, "original": previous, "rebound": after,
                     "predicted_flip": bool(flip), "flip_strength": strength,
                     "shift": after - previous}
            scores.append(score)
            options.append(((int(flip), strength if flip else abs(after - previous), -index, -event),
                            index, event, matches, candidate_pred, runs))
        tested.append({"index": index, "matching": matches, "scores": scores})
        if len(tested) == 8:
            break
    result["matching_candidates"] = diagnostics
    result["tested_candidates"] = tested
    if options:
        _rank, index, event, matches, candidate_pred, runs = max(options, key=lambda value: value[0])
        key = str(event)
        selected_predictions = {"crossing_inside": {"events": {key: candidate_pred["events"][key]},
                                                        "errors": candidate_pred["errors"]},
                                "inside_control": forecast(frozen, runs["inside_control"], [event])[0]}
        original_score = cross[key]["history"]
        new_score = candidate_pred["events"][key]["history"] - predictions["crossing_outside"]["events"][key]["history"]
        result["intervention"] = {"index": index, "permutation": candidates[index].tolist(),
            "focal_event_id": event, "matching": matches, "predictions": selected_predictions,
            "predicted_original": original_score, "predicted_rebound": new_score,
            "predicted_shift": new_score - original_score,
            "predicted_flip": bool(original_score * new_score < 0 and min(abs(original_score), abs(new_score)) >= TOL),
            "baseline_logits": {name: run["logit"] for name, run in runs.items()}}
    return result


def select(dataset):
    config, data, frozen = _load(dataset)
    inputs = [*sorted(BASE.glob(f"{dataset}_*selection.json")),
              *sorted((BASE / "results").glob(f"{dataset}_*selection.json"))]
    inputs = [path for path in inputs if "path_direction" not in path.name]
    contexts, targets = set(), set()
    for path in inputs:
        source = json.loads(path.read_text())
        for row in source.get("selected", source.get("cases", [])):
            probe = row.get("probe", row)
            contexts.add(int(probe["context_node"]))
            targets.add(int(probe.get("target", {}).get("event_id", probe.get("target_event_id"))))
    probes, manifest = select_boundary_probes(data.events, frozen.neighbor_finder, dataset=dataset,
        seed=int(config["seed"]), test_start_ratio=.85, target_count=len(data.events), k=10)
    heldout = [probe.to_dict() for probe in probes if probe.context_node not in contexts
               and probe.target.event_id not in targets][:100]
    if len(heldout) != 100:
        raise RuntimeError("Insufficient new contexts; do not silently shrink or reselect")
    old_path = BASE / f"results/{dataset}_history_prediction_selection.json"
    old = json.loads(old_path.read_text())["selected"][:20]
    output = BASE / f"results/{dataset}_path_direction_selection.json"
    result = {"dataset": dataset, "method": manifest["method"], "seed": config["seed"],
              "excluded_contexts": sorted(contexts), "excluded_targets": sorted(targets),
              "input_hashes": {str(path.relative_to(ROOT)): sha256_file(path) for path in inputs},
              "development": old, "holdout": heldout}
    if output.exists() and json.loads(output.read_text()) != result:
        raise RuntimeError("Attempt to change a frozen selection")
    _save(output, result)
    print(json.dumps({"dataset": dataset, "new_contexts": 100, "excluded_contexts": len(contexts)}), flush=True)


def prepare(dataset):
    config, _, frozen = _load(dataset)
    selection_path = BASE / f"results/{dataset}_path_direction_selection.json"
    selected = json.loads(selection_path.read_text())
    output = BASE / f"results/{dataset}_path_direction_predictions.json"
    files = [*sorted((ROOT / "src/sampling_cliff").glob("*.py")),
             *sorted((ROOT / "tests").glob("*.py")), *sorted((ROOT / "vendor").rglob("*.py")),
             PROTOCOL, selection_path, ROOT / f"configs/{dataset}_full_panel.yaml",
             BASE / "runs/tgat_path_direction/variant_spec.json",
             BASE / "runs/tgat_path_direction/idea_card.md",
             BASE / "runs/tgat_path_direction/command.sh"]
    for name in ("events", "node_features", "edge_features", "checkpoint"):
        files.append(ROOT / config["paths"][name])
    provenance = {str(path.relative_to(ROOT)): sha256_file(path) for path in files}
    with tarfile.open(str(output) + ".sources.tar.gz", "w:gz") as archive:
        for path in files:
            if path.suffix not in (".npy", ".csv", ".pth"):
                archive.add(path, arcname=str(path.relative_to(ROOT)))
    result = {"dataset": dataset, "provenance": provenance,
              "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "development": [], "holdout": []}
    started = time.monotonic()
    for split in ("development", "holdout"):
        for index, stored in enumerate(selected[split]):
            result[split].append(plan_case(frozen, _probe(stored)))
            if (index + 1) % 10 == 0:
                print(json.dumps({"dataset": dataset, "split": split, "predicted": index + 1,
                                  "seconds": time.monotonic() - started}), flush=True)
                _save(str(output) + ".progress.json", result)
    _save(output, result)


def lock():
    output = BASE / "results/tgat_path_direction_lock.json"
    if output.exists():
        raise RuntimeError("Never overwrite prediction lock")
    data = {}
    for dataset in ("wikipedia", "reddit"):
        path = BASE / f"results/{dataset}_path_direction_predictions.json"
        source = json.loads(path.read_text())
        data[dataset] = {"predictions_sha256": sha256_file(path),
                         "holdout_count": len(source["holdout"]),
                         "matched_interventions": sum(row["intervention"] is not None for row in source["holdout"]),
                         "predicted_flips": sum(row["intervention"] is not None and row["intervention"]["predicted_flip"]
                                                for row in source["holdout"])}
    _save(output, {"created_at": datetime.now(timezone.utc).isoformat(), "datasets": data,
                   "protocol_sha256": sha256_file(PROTOCOL)})


def outcomes(frozen, planned):
    probe = _probe(planned["probe"])
    effects, clamps, baselines = {}, {}, {}
    errors = {"baseline_identity": 0., "exact_recomposition": 0., "joint_null": 0.}
    for condition, timestamp in _condition_times(probe).items():
        baseline = capture(frozen, probe, timestamp)
        baselines[condition] = baseline
        errors["baseline_identity"] = max(errors["baseline_identity"],
            abs(baseline["logit"] - planned["baseline_logits"][condition]))
        effects[condition], clamps[condition] = {}, {}
        deltas = local_changes(frozen, baseline, planned["panel"])
        for event in planned["panel"]:
            deleted = capture(frozen, probe, timestamp, deleted=event)
            actual = baseline["logit"] - deleted["logit"]
            effects[condition][str(event)] = actual
            changed = [group["local"] - delta for group, delta in zip(baseline["lower"], deltas[event])]
            exact = top_score(frozen, baseline, event, changed=changed)[0]
            errors["exact_recomposition"] = max(errors["exact_recomposition"], abs(exact - deleted["logit"]))
            if event in planned["diagnostic_ids"]:
                clamps[condition][str(event)] = {}
                for route in ("value", "root"):
                    clamped = capture(frozen, probe, timestamp, deleted=event, reference=baseline, restore=route)
                    clamps[condition][str(event)][route] = clamped["logit"] - deleted["logit"]
    intervention = None
    chosen = planned["intervention"]
    if chosen is not None:
        event = chosen["focal_event_id"]
        intervention = {"event_id": event, "effects": {}, "joint_null_effects": {}}
        for condition in TIMES:
            baseline = baselines[condition]
            if condition in ("outside_control", "crossing_outside"):
                intervention["effects"][condition] = effects[condition][str(event)]
                intervention["joint_null_effects"][condition] = effects[condition][str(event)]
                continue
            rebound = capture(frozen, probe, _condition_times(probe)[condition], "rebound",
                              chosen["permutation"], reference=baseline)
            removed = capture(frozen, probe, _condition_times(probe)[condition], "rebound",
                              chosen["permutation"], deleted=event, reference=baseline)
            joint = capture(frozen, probe, _condition_times(probe)[condition], "joint_null",
                            chosen["permutation"], reference=baseline)
            joint_removed = capture(frozen, probe, _condition_times(probe)[condition], "joint_null",
                                    chosen["permutation"], deleted=event, reference=baseline)
            intervention["effects"][condition] = rebound["logit"] - removed["logit"]
            intervention["joint_null_effects"][condition] = joint["logit"] - joint_removed["logit"]
            errors["joint_null"] = max(errors["joint_null"], abs(joint["logit"] - baseline["logit"]),
                abs(intervention["joint_null_effects"][condition] - effects[condition][str(event)]))
            errors["baseline_identity"] = max(errors["baseline_identity"],
                abs(rebound["logit"] - chosen["baseline_logits"][condition]))
            local = local_changes(frozen, rebound, [event])[event]
            exact = top_score(frozen, rebound, event, changed=[group["local"] - delta for group, delta in zip(rebound["lower"], local)])[0]
            errors["exact_recomposition"] = max(errors["exact_recomposition"], abs(exact - removed["logit"]))
    for name, error in errors.items():
        if error > (1e-6 if name == "baseline_identity" else 1e-5):
            raise RuntimeError(f"Prediction/label identity {name} failed: {error}")
    return {"target_event_id": probe.target.event_id, "effects": effects,
            "path_clamps": clamps, "intervention": intervention, "maximum_errors": errors}


def evaluate(dataset, smoke):
    lock_path = BASE / "results/tgat_path_direction_lock.json"
    locked = json.loads(lock_path.read_text())
    predictions_path = BASE / f"results/{dataset}_path_direction_predictions.json"
    if sha256_file(predictions_path) != locked["datasets"][dataset]["predictions_sha256"]:
        raise RuntimeError("Predictions changed after lock")
    source = json.loads(predictions_path.read_text())
    for path, digest in source["provenance"].items():
        if sha256_file(ROOT / path) != digest:
            raise RuntimeError(f"Source/input changed: {path}")
    _, _, frozen = _load(dataset)
    output = BASE / f"results/{dataset}_path_direction_{'smoke2' if smoke else 'outcomes'}.json"
    result = {"dataset": dataset, "lock_sha256": sha256_file(lock_path), "development": [], "holdout": []}
    started = time.monotonic()
    for split in (("holdout",) if smoke else ("development", "holdout")):
        rows = source[split][:2] if smoke else source[split]
        for index, row in enumerate(rows):
            result[split].append(outcomes(frozen, row))
            if (index + 1) % 10 == 0:
                print(json.dumps({"dataset": dataset, "split": split, "outcomes": index + 1,
                                  "seconds": time.monotonic() - started}), flush=True)
                _save(str(output) + ".progress.json", result)
    result["elapsed_seconds"] = time.monotonic() - started
    _save(output, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("select", "prepare", "lock", "evaluate", "analyze"))
    parser.add_argument("--dataset", choices=("wikipedia", "reddit"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "select":
        select(args.dataset)
    elif args.stage == "prepare":
        prepare(args.dataset)
    elif args.stage == "lock":
        lock()
    elif args.stage == "evaluate":
        evaluate(args.dataset, args.smoke)
    else:
        from .path_direction_analysis import analyze
        analyze()


if __name__ == "__main__":
    main()
