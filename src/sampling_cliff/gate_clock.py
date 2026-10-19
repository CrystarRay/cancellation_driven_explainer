"""Forced admission × retiming: a falsification test of recursive specificity."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess
import tarfile
import time

import numpy as np
import torch

from .experiment import _condition_times
from .data import load_config
from .history_prediction import _load, _probe, rho
from .model import sha256_file
from .overlay import RetimedNeighborFinder
from .path_direction import BASE, NAMES, ROOT, TIMES, _groups, capture, local_changes, top_score
from .tgat_why import _save


PROTOCOL = BASE / "PREREG_TGAT_GATE_CLOCK.md"
RUN = BASE / "runs/tgat_gate_clock"
RESULTS = BASE / "results"
SEED = 20261015


class GateClockFinder(RetimedNeighborFinder):
    """Force root membership consistently at all depths; keep clock independent."""

    def __init__(self, base, probe, root_ids, timestamp, deleted=None):
        super().__init__(base, {probe.retimed_event_id: timestamp},
                         masked_event_ids=set() if deleted is None else {deleted})
        self.windows = {}
        for node, ids in zip((probe.target.source, probe.target.destination), root_ids):
            key = (int(node), float(probe.target.timestamp))
            ids = tuple(int(event) for event in ids if event)
            if key in self.windows and self.windows[key] != ids:
                raise ValueError("Conflicting root memberships")
            self.windows[key] = ids

    def get_temporal_neighbor(self, src_idx_l, cut_time_l, num_neighbors=20,
                              edge_idx_preserve_list=None):
        output = super().get_temporal_neighbor(src_idx_l, cut_time_l, num_neighbors,
                                               edge_idx_preserve_list)
        for row, (node, cutoff) in enumerate(zip(src_idx_l, cut_time_l)):
            wanted = self.windows.get((int(node), float(cutoff)))
            if wanted is None:
                continue
            nodes, events, times = self.find_before(int(node), float(cutoff))
            if not set(wanted).issubset(set(events.tolist())):
                raise RuntimeError("Forced admission includes invisible/future event")
            keep = np.isin(events, wanted)
            keep &= ~np.isin(events, list(self.masked_event_ids))
            if edge_idx_preserve_list is not None:
                keep &= np.isin(events, edge_idx_preserve_list)
            count = int(keep.sum())
            if count > num_neighbors:
                raise RuntimeError("Forced root window exceeds K")
            for array, values in zip(output, (nodes, events, times)):
                array[row] = 0
                array[row, :count] = values[keep]
        return output


def capture_gate(frozen, probe, root_ids, timestamp, deleted=None):
    """Record unchanged native trained computation under a forced sampler."""
    finder = GateClockFinder(frozen.neighbor_finder, probe, root_ids, timestamp, deleted)
    roots, specs, lower_ids = _groups(finder, probe, frozen.num_neighbors)
    lower, top = [], []

    def lower_pre(_module, args):
        index = len(lower)
        lower.append({"ids": lower_ids[index], "cutoffs": np.asarray(specs[index][1]).tolist(),
                      "packet": {name: value.detach().cpu().clone() for name, value in zip(NAMES, args)}})

    def lower_post(_module, _args, output):
        lower[-1]["local"] = output[0].detach().cpu().clone()

    def top_pre(_module, args):
        top.append({name: value.detach().cpu().clone() for name, value in zip(NAMES, args)})

    model = frozen.model
    handles = [model.attn_model_list[0].register_forward_pre_hook(lower_pre),
               model.attn_model_list[0].register_forward_hook(lower_post),
               model.attn_model_list[-1].register_forward_pre_hook(top_pre)]
    original = model.ngh_finder
    try:
        model.ngh_finder = finder
        with torch.no_grad():
            logit = model.get_prob(np.asarray([probe.target.source]), np.asarray([probe.target.destination]),
                                   np.asarray([probe.target.timestamp]), logit=True)
    finally:
        model.ngh_finder = original
        for handle in handles:
            handle.remove()
    if len(lower) != 4 or len(top) != 2:
        raise RuntimeError("Unexpected native gate recording structure")
    return {"logit": float(logit[0]), "lower": lower, "top": top, "root_ids": roots,
            "target_time": probe.target.timestamp}


def field(state):
    return (set(int(x) for x in state["root_ids"].ravel())
            | set().union(*(set(int(x) for x in group["ids"].ravel()) for group in state["lower"]))) - {0}


def sampler_fanout(states, retained_roots):
    counts = []
    changed = []
    for gate in (0, 1):
        before, after = (states[f"g{gate}/{name}"] for name in ("crossing_outside", "crossing_inside"))
        total = 0
        for side in (0, 1):
            mappings = []
            for state in (before, after):
                mappings.append({int(event): set(int(x) for x in state["lower"][side * 2 + 1]["ids"][slot] if x)
                                 for slot, event in enumerate(state["root_ids"][side]) if int(event) in retained_roots})
            if set(mappings[0]) != set(mappings[1]):
                raise RuntimeError("Fanout comparison changed retained root IDs")
            for event in mappings[0]:
                if mappings[0][event] != mappings[1][event]:
                    total += 1
                    changed.append({"gate": gate, "side": side, "root_event_id": event,
                                    "before": sorted(mappings[0][event]), "after": sorted(mappings[1][event])})
        counts.append(total)
    return {"score": sum(counts), "per_gate": counts, "changed_packets": changed}


def plan_gate_case(frozen, probe):
    times = _condition_times(probe)
    native = {name: capture(frozen, probe, timestamp) for name, timestamp in times.items()}
    windows = [native[name]["root_ids"].tolist() for name in ("crossing_outside", "crossing_inside")]
    states = {f"g{gate}/{name}": capture_gate(frozen, probe, windows[gate], timestamp)
              for gate in (0, 1) for name, timestamp in times.items()}
    errors = {"natural_diagonal": 0., "baseline_replay": 0.}
    for name in TIMES:
        gate = 0 if name in TIMES[:2] else 1
        state = states[f"g{gate}/{name}"]
        if not np.array_equal(state["root_ids"], native[name]["root_ids"]):
            raise RuntimeError("Natural diagonal root IDs changed")
        errors["natural_diagonal"] = max(errors["natural_diagonal"], abs(state["logit"] - native[name]["logit"]))
    for key, state in states.items():
        errors["baseline_replay"] = max(errors["baseline_replay"], abs(top_score(frozen, state)[0] - state["logit"]))
        if set(state["root_ids"].ravel()) != set(np.asarray(windows[int(key[1])]).ravel()):
            raise RuntimeError("Forced gate changed membership across clock conditions")
    if max(errors.values()) > 1e-6:
        raise RuntimeError(f"Gate preparation identity failed: {errors}")
    boundary = {0, probe.retimed_event_id, probe.displaced_event_id}
    retained_roots = (set(native["crossing_outside"]["root_ids"].ravel())
                      & set(native["crossing_inside"]["root_ids"].ravel())) - boundary
    ancestors = set()
    side = 0 if probe.root_side == "source" else 1
    for state in native.values():
        candidate = probe.retimed_event_id if probe.retimed_event_id in state["root_ids"][side] else probe.displaced_event_id
        slot, = np.flatnonzero(state["root_ids"][side] == candidate)
        ancestors.update(int(x) for x in state["lower"][side * 2 + 1]["ids"][slot])
    natural_retained = field(native["crossing_outside"]) & field(native["crossing_inside"])
    original_panel = sorted(int(x) for x in (retained_roots | ancestors) & natural_retained - boundary)
    common = set.intersection(*(field(state) for state in states.values()))
    panel = sorted(set(original_panel) & common)
    if not panel:
        raise RuntimeError("Empty all-cell retained panel; do not silently drop case")
    return {"probe": probe.to_dict(), "windows": windows, "panel": panel,
            "original_panel": original_panel, "fanout": sampler_fanout(states, retained_roots),
            "baseline_logits": {key: state["logit"] for key, state in states.items()},
            "root_ids": {key: state["root_ids"].tolist() for key, state in states.items()},
            "lower_ids": {key: [group["ids"].tolist() for group in state["lower"]] for key, state in states.items()},
            "errors": errors}


def provenance(dataset, inputs):
    config = load_config(ROOT / f"configs/{dataset}_full_panel.yaml")
    files = [*sorted((ROOT / "src/sampling_cliff").glob("*.py")),
             *sorted((ROOT / "tests").glob("*.py")), *sorted((ROOT / "vendor").rglob("*.py")),
             PROTOCOL, RUN / "idea_card.md", RUN / "variant_spec.json",
             RUN / "gate_command.sh", RUN / "oracle_command.sh", ROOT / f"configs/{dataset}_full_panel.yaml",
             *inputs]
    for key in ("events", "node_features", "edge_features", "checkpoint"):
        files.append(ROOT / config["paths"][key])
    files = list(dict.fromkeys(files))
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in files}


def save_plan(dataset, kind, plans, inputs):
    path = RESULTS / f"{dataset}_{kind}_plans.json"
    lock = RESULTS / f"{dataset}_{kind}_lock.json"
    if path.exists() or lock.exists():
        raise RuntimeError("Never overwrite an existing source/selection lock")
    hashes = provenance(dataset, inputs)
    _save(path, {"dataset": dataset, "kind": kind, "provenance": hashes,
                 "created_at": datetime.now(timezone.utc).isoformat(),
                 "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                 "cases": plans})
    with tarfile.open(str(path) + ".sources.tar.gz", "w:gz") as archive:
        for relative in hashes:
            file = ROOT / relative
            if file.suffix not in (".npy", ".csv", ".pth"):
                archive.add(file, arcname=relative)
    _save(lock, {"plans_sha256": sha256_file(path), "created_at": datetime.now(timezone.utc).isoformat(),
                 "protocol_sha256": sha256_file(PROTOCOL), "case_count": len(plans)})


def read_plan(dataset, kind):
    path = RESULTS / f"{dataset}_{kind}_plans.json"
    lock = RESULTS / f"{dataset}_{kind}_lock.json"
    locked = json.loads(lock.read_text())
    if sha256_file(path) != locked["plans_sha256"] or sha256_file(PROTOCOL) != locked["protocol_sha256"]:
        raise RuntimeError("Locked plan/protocol changed")
    source = json.loads(path.read_text())
    for relative, digest in source["provenance"].items():
        if sha256_file(ROOT / relative) != digest:
            raise RuntimeError(f"Locked source/asset changed: {relative}")
    return source, sha256_file(lock)


def prepare(dataset):
    _, _, frozen = _load(dataset)
    path = RESULTS / f"{dataset}_path_direction_predictions.json"
    old = json.loads(path.read_text())
    started = time.monotonic()
    plans = []
    for index, row in enumerate(old["holdout"]):
        planned = plan_gate_case(frozen, _probe(row["probe"]))
        if not set(planned["panel"]).issubset(row["panel"]):
            raise RuntimeError("Gate panel not within prior targeted panel")
        plans.append(planned)
        if (index + 1) % 10 == 0:
            print(json.dumps({"stage": "gate_prepare", "dataset": dataset, "completed": index + 1,
                              "seconds": time.monotonic() - started}), flush=True)
    save_plan(dataset, "gate_clock", plans, [path, RESULTS / f"{dataset}_path_direction_outcomes.json"])


def derive_vectors(full, frozen, panel):
    result = {}
    for kind, effects in (("full", full), ("frozen", frozen),
                          ("recursive", {key: {str(event): full[key][str(event)] - frozen[key][str(event)]
                                                for event in panel} for key in full})):
        vectors = {name: [] for name in ("C", "G", "T", "I", "outside_control", "inside_control")}
        for event in panel:
            key = str(event)
            gate = {name: effects[f"g1/{name}"][key] - effects[f"g0/{name}"][key] for name in TIMES}
            c = effects["g1/crossing_inside"][key] - effects["g0/crossing_outside"][key]
            t = effects["g0/crossing_inside"][key] - effects["g0/crossing_outside"][key]
            i = gate["crossing_inside"] - gate["crossing_outside"]
            if abs(c - gate["crossing_outside"] - t - i) > 1e-10:
                raise RuntimeError("Gate-clock factorial identity failed")
            for name, value in (("C", c), ("G", gate["crossing_outside"]), ("T", t), ("I", i),
                                ("outside_control", gate["crossing_outside"] - gate["outside_control"]),
                                ("inside_control", gate["inside_control"] - gate["crossing_inside"])):
                vectors[name].append(value)
        norms = {key: float(np.mean(np.abs(value))) for key, value in vectors.items()}
        c, g = (np.asarray(vectors[name]) for name in ("C", "G"))
        denominator = np.linalg.norm(c) * np.linalg.norm(g)
        result[kind] = {"vectors": vectors, "norms": norms,
                        "excess": norms["I"] - max(norms["outside_control"], norms["inside_control"]),
                        "natural_generic_raw_mean_distance": float(np.abs(c-g).mean()),
                        "natural_generic_nl1": float(np.abs(c-g).sum() / max(np.abs(c).sum() + np.abs(g).sum(), 1e-12)),
                        "natural_generic_cosine": float(np.dot(c,g)/denominator) if denominator else None,
                        "generic_natural_norm_ratio": norms["G"] / max(norms["C"], 1e-12)}
    return result


def evaluate_case(frozen, planned, prior):
    probe = _probe(planned["probe"])
    full, fixed = {}, {}
    errors = {"baseline_identity": 0., "exact_recomposition": 0., "natural_diagonal_masked": 0.}
    for gate in (0, 1):
        for name, timestamp in _condition_times(probe).items():
            key = f"g{gate}/{name}"
            baseline = capture_gate(frozen, probe, planned["windows"][gate], timestamp)
            errors["baseline_identity"] = max(errors["baseline_identity"], abs(baseline["logit"] - planned["baseline_logits"][key]),
                                               abs(top_score(frozen, baseline)[0] - baseline["logit"]))
            deltas = local_changes(frozen, baseline, planned["panel"])
            full[key], fixed[key] = {}, {}
            for event in planned["panel"]:
                removed = capture_gate(frozen, probe, planned["windows"][gate], timestamp, event)
                full[key][str(event)] = baseline["logit"] - removed["logit"]
                fixed[key][str(event)] = baseline["logit"] - top_score(frozen, baseline, event)[0]
                changed = [group["local"] - delta for group, delta in zip(baseline["lower"], deltas[event])]
                exact = top_score(frozen, baseline, event, changed=changed)[0]
                errors["exact_recomposition"] = max(errors["exact_recomposition"], abs(exact - removed["logit"]))
                if gate == (0 if name in TIMES[:2] else 1):
                    errors["natural_diagonal_masked"] = max(errors["natural_diagonal_masked"],
                        abs(full[key][str(event)] - prior["effects"][name][str(event)]))
    for name, error in errors.items():
        if error > (1e-6 if name == "baseline_identity" else 1e-5):
            raise RuntimeError(f"Gate outcome identity {name}: {error}")
    return {"target_event_id": probe.target.event_id, "panel": planned["panel"],
            "full": full, "frozen": fixed, "derived": derive_vectors(full, fixed, planned["panel"]),
            "maximum_errors": errors}


def evaluate(dataset, smoke):
    source, lock_hash = read_plan(dataset, "gate_clock")
    prior = json.loads((RESULTS / f"{dataset}_path_direction_outcomes.json").read_text())["holdout"]
    _, _, frozen = _load(dataset)
    output = RESULTS / f"{dataset}_gate_clock_{'smoke2' if smoke else 'outcomes'}.json"
    if output.exists():
        raise RuntimeError("Do not overwrite completed outcomes")
    result = {"dataset": dataset, "lock_sha256": lock_hash, "cases": []}
    started = time.monotonic()
    for index, row in enumerate(source["cases"][:2] if smoke else source["cases"]):
        if row["probe"]["target"]["event_id"] != prior[index]["target_event_id"]:
            raise RuntimeError("Prior outcome alignment changed")
        result["cases"].append(evaluate_case(frozen, row, prior[index]))
        if (index + 1) % 10 == 0:
            print(json.dumps({"stage": "gate_outcomes", "dataset": dataset, "completed": index + 1,
                              "seconds": time.monotonic() - started}), flush=True)
            _save(str(output) + ".progress.json", result)
    result["elapsed_seconds"] = time.monotonic() - started
    _save(output, result)


def median_record(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    boot = np.median(rng.choice(values, (10000, len(values))), axis=1)
    return {"median": float(np.median(values)), "bootstrap_95_interval": np.quantile(boot,[.025,.975]).tolist(),
            "positive_count": int(np.sum(values > 0)), "above_point01_count": int(np.sum(values > .01)),
            "case_count": len(values)}


def summarize_dataset(plans, actual):
    cases = actual["cases"]
    excess = median_record([row["derived"]["recursive"]["excess"] for row in cases])
    gate = bool(excess["median"] >= .01 and excess["above_point01_count"] >= .60 * len(cases)
                and excess["bootstrap_95_interval"][0] > 0)
    fanout = [row["fanout"]["score"] for row in plans["cases"]]
    return {"case_count": len(cases), "event_count": sum(len(row["panel"]) for row in cases),
            "strong_interaction_gate": gate, "primary_recursive_excess": excess,
            "summary": {kind: {name: median_record([row["derived"][kind]["norms"][name] for row in cases])
                                for name in cases[0]["derived"][kind]["norms"]}
                        for kind in ("full", "frozen", "recursive")},
            "natural_generic": {kind: {name: median_record([row["derived"][kind][name] for row in cases
                                                            if row["derived"][kind][name] is not None])
                                       for name in ("natural_generic_raw_mean_distance", "natural_generic_nl1",
                                                    "natural_generic_cosine", "generic_natural_norm_ratio")}
                                for kind in ("full", "frozen", "recursive")},
            "maximum_errors": {name: max(row["maximum_errors"][name] for row in cases)
                               for name in cases[0]["maximum_errors"]},
            "fanout_values": fanout, "fanout_median": float(np.median(fanout)),
            "fanout_nonzero": int(np.sum(np.asarray(fanout) > 0)),
            "fanout_development_rho": rho(fanout, [row["derived"]["recursive"]["excess"] for row in cases]),
            "fanout_split_low_count": sum(value <= np.median(fanout) for value in fanout),
            "fanout_split_high_count": sum(value > np.median(fanout) for value in fanout)}


def analyze():
    result = {"datasets": {}}
    for dataset in ("wikipedia", "reddit"):
        plans, _ = read_plan(dataset, "gate_clock")
        path = RESULTS / f"{dataset}_gate_clock_outcomes.json"
        actual = json.loads(path.read_text())
        smoke = json.loads((RESULTS / f"{dataset}_gate_clock_smoke2.json").read_text())
        if smoke["cases"] != actual["cases"][:2]:
            raise RuntimeError("Gate smoke/full repeat failed")
        row = summarize_dataset(plans, actual)
        row.update({"outcomes_sha256": sha256_file(path), "smoke_exact_repeat": True})
        result["datasets"][dataset] = row
    result["replicated_strong_interaction"] = all(row["strong_interaction_gate"] for row in result["datasets"].values())
    coverage = all(min(row["fanout_split_low_count"], row["fanout_split_high_count"]) >= 20
                   for row in result["datasets"].values())
    result["stage_C_eligible"] = result["replicated_strong_interaction"] and coverage
    result["stage_C_decision"] = ("PROCEED_FIXED_FANOUT" if result["stage_C_eligible"] else
        "SKIP_STRONG_INTERACTION_GATE_FAILED" if not result["replicated_strong_interaction"] else
        "SKIP_FIXED_PROPERTY_INSUFFICIENT_VARIATION")
    _save(RESULTS / "tgat_gate_clock_analysis.json", result)
    print(json.dumps({key: result[key] for key in ("replicated_strong_interaction", "stage_C_eligible", "stage_C_decision")}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "evaluate", "analyze"))
    parser.add_argument("--dataset", choices=("wikipedia", "reddit"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.dataset)
    elif args.stage == "evaluate":
        evaluate(args.dataset, args.smoke)
    else:
        analyze()


if __name__ == "__main__":
    main()
