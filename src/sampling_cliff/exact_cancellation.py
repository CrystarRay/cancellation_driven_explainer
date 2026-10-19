"""Exact conditional route interventions for cancellation of historical influence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import subprocess
import tarfile
import time

import numpy as np
import torch

from .data import load_config
from .gate_clock import GateClockFinder, capture_gate
from .history_prediction import _load, _probe
from .model import sha256_file
from .path_direction import BASE, ROOT, _groups, local_changes, padding, top_score
from .tgat_why import _save


RESULTS = BASE / "results"
RUN = BASE / "runs/tgat_exact_cancellation"
PROTOCOL = BASE / "PREREG_TGAT_EXACT_CANCELLATION.md"
SEED, TOL = 20261015, .01


def route_inputs(frozen, baseline, deleted=None, deltas=None, bits=7):
    """Apply local deletion changes separately to root, Key and Value histories."""
    inputs = []
    for side, state in enumerate(baseline["top"]):
        src, key, value = (state[name].to(frozen.device).clone() for name in ("src", "seq", "seq"))
        edge, lag, mask = (state[name].to(frozen.device).clone() for name in ("seq_e", "seq_t", "mask"))
        if deleted is not None and deltas is not None:
            if bits & 1:
                src -= deltas[side * 2].to(frozen.device)
            if bits & 2:
                key -= deltas[side * 2 + 1].unsqueeze(0).to(frozen.device)
            if bits & 4:
                value -= deltas[side * 2 + 1].unsqueeze(0).to(frozen.device)
        if deleted is not None:
            removed = np.flatnonzero(baseline["root_ids"][side] == deleted)
            if len(removed):
                null_h, null_e, null_t = padding(frozen, baseline["target_time"])
                key[:, removed], value[:, removed] = null_h, null_h
                edge[:, removed], lag[:, removed], mask[:, removed] = null_e, null_t, True
        inputs.append({"src": src, "key": key, "value": value, "edge": edge, "lag": lag, "mask": mask,
                       "src_t": state["src_t"].to(frozen.device)})
    return inputs


def score_inputs(frozen, inputs):
    embeddings = []
    with torch.no_grad():
        for state in inputs:
            src = state["src"]
            query = torch.cat([src.unsqueeze(1), torch.zeros_like(src.unsqueeze(1)), state["src_t"]], dim=-1)
            key = torch.cat([state["key"], state["edge"], state["lag"]], dim=-1)
            value = torch.cat([state["value"], state["edge"], state["lag"]], dim=-1)
            layer = frozen.model.attn_model_list[-1]
            output = layer.multi_head_target(query, key, value, mask=state["mask"].unsqueeze(1))[0]
            embeddings.append(layer.merger(output.squeeze(1), src))
        logit = frozen.model.affinity_score(*embeddings).reshape(-1)[0]
    return float(logit)


def route_score(frozen, baseline, deleted=None, deltas=None, bits=7):
    return score_inputs(frozen, route_inputs(frozen, baseline, deleted, deltas, bits))


def physical_paths(baseline, event, deltas):
    """Count actual lower packets, never count one packet's K/V twice."""
    paths = []
    for group_index, group in enumerate(baseline["lower"]):
        for row in np.flatnonzero(np.any(group["ids"] == event, axis=1)):
            root = group_index % 2 == 0
            root_event = 0 if root else int(baseline["root_ids"][group_index // 2, row])
            if not root and (not root_event or root_event == event):
                continue
            name = f"{group_index // 2}/root" if root else f"{group_index // 2}/event:{root_event}"
            paths.append({"name": name, "group": group_index, "row": int(row), "root_event_id": root_event,
                          "ids": [int(x) for x in group["ids"][row] if x],
                          "delta_norm": float(deltas[group_index][row].norm()),
                          "baseline_norm": float(group["local"][row].norm())})
    return paths


def packet_partition(deltas, paths, focal_name, complement=False):
    result = [torch.zeros_like(value) for value in deltas]
    for path in paths:
        selected = path["name"] == focal_name
        if selected != complement:
            result[path["group"]][path["row"]] = deltas[path["group"]][path["row"]]
    return result


def cancellation_record(d0, dp, dc, da, eligible=True):
    ep, ec, ea = dp - d0, dc - d0, da - d0
    recursive_gain = max(abs(ep), abs(ec)) - abs(ea)
    total_gain = max(abs(dp), abs(dc)) - abs(da)
    interaction = ea - ep - ec
    qualified = bool(eligible and ep * ec < 0 and min(abs(ep), abs(ec)) >= TOL
                     and recursive_gain >= TOL and total_gain >= TOL)
    return {"d0": d0, "dp": dp, "dc": dc, "da": da, "ep": ep, "ec": ec, "ea": ea,
            "recursive_gain": recursive_gain, "total_gain": total_gain,
            "interaction": interaction, "interaction_budget_ratio": abs(interaction) / max(abs(ep) + abs(ec), 1e-12),
            "opposed_meaningful": bool(ep * ec < 0 and min(abs(ep), abs(ec)) >= TOL),
            "approximately_additive": bool(abs(interaction) <= .25 * (abs(ep) + abs(ec))),
            "eligible": bool(eligible), "qualified": qualified}


def native_clamped_score(frozen, probe, windows, timestamp, baseline, event, inputs):
    """Independently run native masked inference with narrow top input hooks."""
    finder = GateClockFinder(frozen.neighbor_finder, probe, windows, timestamp, event)
    root_ids = _groups(finder, probe, frozen.num_neighbors)[0]
    counters = {"top": 0, "key": 0, "value": 0}

    def top_pre(_module, args):
        side = counters["top"]
        counters["top"] += 1
        values = list(args)
        values[0] = inputs[side]["src"]
        return tuple(values)

    def projection_pre(kind):
        def hook(_module, args):
            side = counters[kind]
            counters[kind] += 1
            values = args[0].clone()
            width = inputs[side][kind].shape[-1]
            original = {int(edge): slot for slot, edge in enumerate(baseline["root_ids"][side]) if edge}
            for slot, edge in enumerate(root_ids[side]):
                if edge:
                    values[:, slot, :width] = inputs[side][kind][:, original[int(edge)]]
            return (values,)
        return hook

    model = frozen.model
    layer = model.attn_model_list[-1]
    handles = [layer.register_forward_pre_hook(top_pre),
               layer.multi_head_target.w_ks.register_forward_pre_hook(projection_pre("key")),
               layer.multi_head_target.w_vs.register_forward_pre_hook(projection_pre("value"))]
    old = model.ngh_finder
    try:
        model.ngh_finder = finder
        with torch.no_grad():
            logit = model.get_prob(np.asarray([probe.target.source]), np.asarray([probe.target.destination]),
                                   np.asarray([probe.target.timestamp]), logit=True)
    finally:
        model.ngh_finder = old
        for handle in handles:
            handle.remove()
    if counters != {"top": 2, "key": 2, "value": 2}:
        raise RuntimeError("Unexpected native route hook counts")
    return float(logit[0])


def plan_case(frozen, events, probe, windows, panel):
    timestamp = probe.crossing_outside_time
    states = [capture_gate(frozen, probe, window, timestamp) for window in windows]
    changes = [local_changes(frozen, state, panel) for state in states]
    retained = (set(np.asarray(windows[0]).ravel()) & set(np.asarray(windows[1]).ravel())) - {
        0, probe.retimed_event_id, probe.displaced_event_id}
    rows = {}
    finder = GateClockFinder(frozen.neighbor_finder, probe, windows[0], timestamp)
    errors = {"unmasked_identity": 0.}
    for state in states:
        for bits in range(8):
            errors["unmasked_identity"] = max(errors["unmasked_identity"], abs(route_score(frozen, state, bits=bits) - state["logit"]))
    for event in panel:
        paths = physical_paths(states[0], event, changes[0][event])
        stable = [path for path in paths if path["group"] % 2 == 0 or path["root_event_id"] in retained]
        focal = min(stable, key=lambda p: (-p["delta_norm"], p["group"], p["row"])) if stable else None
        if focal is None:
            focal_name, overlap, p_norm, p_base = None, 0., 0., 0.
        else:
            focal_name, p_norm, p_base = focal["name"], focal["delta_norm"], focal["baseline_norm"]
            a = set(focal["ids"]) - {event}
            similarities = []
            for path in paths:
                if path["name"] == focal_name:
                    continue
                b = set(path["ids"]) - {event}
                similarities.append(len(a & b) / len(a | b) if a | b else 0.)
            overlap = float(np.mean(similarities)) if similarities else 0.
        other_norm = math.sqrt(sum(path["delta_norm"] ** 2 for path in paths if path["name"] != focal_name))
        other_base = math.sqrt(sum(path["baseline_norm"] ** 2 for path in paths if path["name"] != focal_name))
        row = events.iloc[event - 1]
        nodes, _, _ = finder.find_before(int(row.u), probe.target.timestamp)
        frequency = int(np.sum(nodes == int(row.i)))
        new_paths = physical_paths(states[1], event, changes[1][event])
        rows[str(event)] = {"paths": paths, "new_paths": new_paths, "focal_name": focal_name,
                            "path_count": len(paths), "eligible": len(paths) >= 2 and focal is not None,
                            "overlap": overlap, "pair_frequency": frequency,
                            "control_features": [math.log1p(len(paths)), math.log1p(frequency),
                                math.log1p(p_norm / max(p_base, 1e-12)),
                                math.log1p(other_norm / max(other_base, 1e-12))]}
    if errors["unmasked_identity"] > 1e-6:
        raise RuntimeError(f"Unmasked route identity failed: {errors}")
    return {"probe": probe.to_dict(), "windows": windows, "panel": panel, "diagnostic_ids": panel[:3],
            "baseline_logits": [state["logit"] for state in states], "events": rows, "errors": errors}


def source_hashes(dataset, inputs):
    config = load_config(ROOT / f"configs/{dataset}_full_panel.yaml")
    files = [*sorted((ROOT / "src/sampling_cliff").glob("*.py")), *sorted((ROOT / "tests").glob("*.py")),
             *sorted((ROOT / "vendor").rglob("*.py")), PROTOCOL, RUN / "idea_card.md", RUN / "variant_spec.json",
             RUN / "command.sh", ROOT / f"configs/{dataset}_full_panel.yaml", *inputs]
    files += [ROOT / config["paths"][name] for name in ("events", "node_features", "edge_features", "checkpoint")]
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in dict.fromkeys(files)}


def prepare(dataset):
    _, data, frozen = _load(dataset)
    selection_path = RESULTS / f"{dataset}_gate_clock_plans.json"
    source = json.loads(selection_path.read_text())
    output = RESULTS / f"{dataset}_exact_cancellation_plans.json"
    lock_path = RESULTS / f"{dataset}_exact_cancellation_lock.json"
    if output.exists() or lock_path.exists():
        raise RuntimeError("Never overwrite completed route plans/locks")
    started = time.monotonic()
    cases = []
    for index, row in enumerate(source["cases"]):
        cases.append(plan_case(frozen, data.events, _probe(row["probe"]), row["windows"], row["panel"]))
        if (index + 1) % 10 == 0:
            print(json.dumps({"stage": "route_prepare", "dataset": dataset, "completed": index + 1,
                              "seconds": time.monotonic() - started}), flush=True)
    hashes = source_hashes(dataset, [selection_path, RESULTS / f"{dataset}_gate_clock_outcomes.json"])
    _save(output, {"dataset": dataset, "cases": cases, "provenance": hashes,
                   "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()})
    with tarfile.open(str(output) + ".sources.tar.gz", "w:gz") as archive:
        for relative in hashes:
            path = ROOT / relative
            if path.suffix not in (".npy", ".csv", ".pth"):
                archive.add(path, arcname=relative)
    _save(lock_path, {"plans_sha256": sha256_file(output), "protocol_sha256": sha256_file(PROTOCOL),
                      "created_at": datetime.now(timezone.utc).isoformat(), "case_count": len(cases)})


def read_plans(dataset):
    path = RESULTS / f"{dataset}_exact_cancellation_plans.json"
    lock_path = RESULTS / f"{dataset}_exact_cancellation_lock.json"
    lock = json.loads(lock_path.read_text())
    if sha256_file(path) != lock["plans_sha256"] or sha256_file(PROTOCOL) != lock["protocol_sha256"]:
        raise RuntimeError("Route plans/protocol changed after locking")
    source = json.loads(path.read_text())
    for relative, digest in source["provenance"].items():
        if sha256_file(ROOT / relative) != digest:
            raise RuntimeError(f"Locked route source/asset changed: {relative}")
    return source, sha256_file(lock_path)


def evaluate_case(frozen, planned, prior):
    probe = _probe(planned["probe"])
    timestamp = probe.crossing_outside_time
    result = {"target_event_id": probe.target.event_id, "contexts": {}}
    errors = {"unmasked_identity": 0., "full_native": 0., "frozen_replay": 0., "native_clamps": 0.}
    for context, windows in zip(("old", "new"), planned["windows"]):
        gate = 0 if context == "old" else 1
        baseline = capture_gate(frozen, probe, windows, timestamp)
        changes = local_changes(frozen, baseline, planned["panel"])
        errors["unmasked_identity"] = max(errors["unmasked_identity"], abs(baseline["logit"] - planned["baseline_logits"][gate]))
        events = {}
        for event in planned["panel"]:
            key = str(event)
            delta = changes[event]
            effects = {str(bits): baseline["logit"] - route_score(frozen, baseline, event, delta, bits) for bits in range(8)}
            paths = physical_paths(baseline, event, delta)
            focal_name = planned["events"][key]["focal_name"]
            selected = packet_partition(delta, paths, focal_name)
            complement = packet_partition(delta, paths, focal_name, complement=True)
            dp = baseline["logit"] - route_score(frozen, baseline, event, selected)
            dc = baseline["logit"] - route_score(frozen, baseline, event, complement)
            eligible = len(paths) >= 2 and any(path["name"] == focal_name for path in paths)
            physical = cancellation_record(effects["0"], dp, dc, effects["7"], eligible)
            projections = {name: cancellation_record(effects["0"], effects[str(bits)], effects[str(7-bits)], effects["7"])
                           for name, bits in (("root_vs_neighbors",1),("key_vs_rest",2),("value_vs_rest",4))}
            prior_key = f"g{gate}/crossing_outside"
            errors["full_native"] = max(errors["full_native"], abs(effects["7"] - prior["full"][prior_key][key]))
            errors["frozen_replay"] = max(errors["frozen_replay"], abs(effects["0"] - prior["frozen"][prior_key][key]),
                                            abs(effects["0"] - (baseline["logit"] - top_score(frozen, baseline, event)[0])))
            if event in planned["diagnostic_ids"]:
                for bits in range(8):
                    inputs = route_inputs(frozen, baseline, event, delta, bits)
                    native = native_clamped_score(frozen, probe, windows, timestamp, baseline, event, inputs)
                    errors["native_clamps"] = max(errors["native_clamps"], abs(baseline["logit"] - native - effects[str(bits)]))
                for partial, expected in ((selected,dp),(complement,dc)):
                    inputs = route_inputs(frozen, baseline, event, partial)
                    native = native_clamped_score(frozen, probe, windows, timestamp, baseline, event, inputs)
                    errors["native_clamps"] = max(errors["native_clamps"], abs(baseline["logit"] - native - expected))
            events[key] = {"projection_effects": effects, "projection_partitions": projections,
                           "physical": physical, "path_count": len(paths), "focal_name": focal_name}
        result["contexts"][context] = events
    for name, error in errors.items():
        if error > (1e-6 if name == "unmasked_identity" else 1e-5):
            raise RuntimeError(f"Exact route identity {name}: {error}")
    result["maximum_errors"] = errors
    return result


def evaluate(dataset, smoke):
    source, lock_hash = read_plans(dataset)
    prior = json.loads((RESULTS / f"{dataset}_gate_clock_outcomes.json").read_text())["cases"]
    _, _, frozen = _load(dataset)
    path = RESULTS / f"{dataset}_exact_cancellation_{'smoke2' if smoke else 'outcomes'}.json"
    if path.exists():
        raise RuntimeError("Never overwrite completed exact route outcomes")
    result = {"dataset": dataset, "lock_sha256": lock_hash, "cases": []}
    started = time.monotonic()
    for index, planned in enumerate(source["cases"][:2] if smoke else source["cases"]):
        if planned["probe"]["target"]["event_id"] != prior[index]["target_event_id"]:
            raise RuntimeError("Prior/new exact route cases misaligned")
        result["cases"].append(evaluate_case(frozen, planned, prior[index]))
        if (index + 1) % 10 == 0:
            print(json.dumps({"stage": "route_outcomes", "dataset": dataset, "completed": index + 1,
                              "seconds": time.monotonic() - started}), flush=True)
            _save(str(path) + ".progress.json", result)
    result["elapsed_seconds"] = time.monotonic() - started
    _save(path, result)


def rate_record(values):
    if not values:
        return {"mean": None, "bootstrap_95_interval": None, "context_count": 0}
    rng = np.random.default_rng(SEED)
    boot = rng.choice(values, (10000,len(values))).mean(1)
    return {"mean": float(np.mean(values)), "bootstrap_95_interval": np.quantile(boot,[.025,.975]).tolist(),
            "context_count": len(values)}


def summarize(plans, outcomes):
    n = len(outcomes["cases"])
    rates, context_success, modulation, eligible_events, qualified_events = [], 0, 0, 0, 0
    releases, onsets, approximate, projection_qualified = 0, 0, 0, 0
    single_projection, single_total = 0, 0
    overlap, overlap_queries = [], []
    for planned, actual in zip(plans["cases"],outcomes["cases"]):
        eligible, qualified, transitions = [], [], []
        for event in planned["panel"]:
            key = str(event)
            a, b = actual["contexts"]["old"][key], actual["contexts"]["new"][key]
            pa, pb = a["physical"], b["physical"]
            projection = any(row["qualified"] for row in a["projection_partitions"].values())
            projection_qualified += int(projection)
            if a["path_count"] == 1:
                single_total += 1
                single_projection += int(projection)
            if planned["events"][key]["eligible"]:
                eligible.append(event)
                qualified.append(pa["qualified"])
                overlap.append(planned["events"][key]["overlap"])
                overlap_queries.append(planned["probe"]["target"]["event_id"])
                approximate += int(pa["qualified"] and pa["approximately_additive"])
            changed = (pa["qualified"] != pb["qualified"] and abs(pa["recursive_gain"] - pb["recursive_gain"]) >= TOL)
            transitions.append(changed)
            releases += int(changed and pa["qualified"])
            onsets += int(changed and pb["qualified"])
        eligible_events += len(eligible)
        qualified_events += sum(qualified)
        if eligible:
            rates.append(sum(qualified) / len(eligible))
        context_success += int(any(qualified))
        modulation += int(any(transitions))
    rate = rate_record(rates)
    existence = context_success >= 10
    prevalence = bool(context_success >= 30 and rate["mean"] is not None and rate["mean"] >= .20
                      and rate["bootstrap_95_interval"][0] > .10)
    threshold = float(np.median(overlap)) if overlap else None
    low = {query for score,query in zip(overlap,overlap_queries) if score <= threshold}
    high = {query for score,query in zip(overlap,overlap_queries) if score > threshold}
    return {"case_count": n, "event_count": sum(len(row["panel"]) for row in plans["cases"]),
            "eligible_events": eligible_events, "eligible_contexts": len(rates), "qualified_events": qualified_events,
            "qualified_contexts": context_success, "eligible_query_weighted_rate": rate,
            "causal_existence_gate": existence, "prevalence_gate": prevalence,
            "modulation_contexts": modulation, "modulation_gate": modulation >= 10,
            "released_event_contexts": releases, "onset_event_contexts": onsets,
            "qualified_approximately_additive_events": approximate,
            "projection_qualified_events": projection_qualified,
            "single_physical_path_projection_cancellation": {"qualified":single_projection,"events":single_total},
            "overlap_development_median": threshold, "overlap_low_contexts": len(low), "overlap_high_contexts": len(high),
            "maximum_errors": {name:max(row["maximum_errors"][name] for row in outcomes["cases"])
                               for name in outcomes["cases"][0]["maximum_errors"]}}


def analyze():
    result = {"datasets": {}}
    for dataset in ("wikipedia","reddit"):
        plans,_ = read_plans(dataset)
        path = RESULTS / f"{dataset}_exact_cancellation_outcomes.json"
        outcomes = json.loads(path.read_text())
        smoke = json.loads((RESULTS / f"{dataset}_exact_cancellation_smoke2.json").read_text())
        if smoke["cases"] != outcomes["cases"][:2]:
            raise RuntimeError("Exact cancellation smoke/full repeat failed")
        row = summarize(plans,outcomes)
        row.update({"smoke_exact_repeat":True,"outcomes_sha256":sha256_file(path)})
        result["datasets"][dataset] = row
    result["replicated_causal_existence"] = all(row["causal_existence_gate"] for row in result["datasets"].values())
    result["replicated_modulation"] = all(row["modulation_gate"] for row in result["datasets"].values())
    variation = all(min(row["overlap_low_contexts"],row["overlap_high_contexts"])>=20 for row in result["datasets"].values())
    result["prospective_stage_eligible"] = result["replicated_causal_existence"] and result["replicated_modulation"] and variation
    result["prospective_decision"] = ("PROCEED_FIXED_OVERLAP" if result["prospective_stage_eligible"] else
        "SKIP_CAUSAL_EXISTENCE_FAILED" if not result["replicated_causal_existence"] else
        "SKIP_CONTEXT_MODULATION_FAILED" if not result["replicated_modulation"] else "SKIP_FIXED_CONDITION_LOW_VARIATION")
    _save(RESULTS / "tgat_exact_cancellation_analysis.json",result)
    print(json.dumps(result,indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","evaluate","analyze"))
    parser.add_argument("--dataset",choices=("wikipedia","reddit"))
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare": prepare(args.dataset)
    elif args.stage == "evaluate": evaluate(args.dataset,args.smoke)
    else: analyze()


if __name__ == "__main__":
    main()
