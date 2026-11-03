"""Locked direct-autograd event-importance pilot on native frozen TGAT."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "agop_event_selection_v1"
sys.path.insert(0, str(BASE))
from experiment import (SEED, setup, target_from_id, trace_receptive_field,
                        sha256_file, write_json)
from gates import MessageGates, attention_scores


def rank(values):
    _, inv, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts)-counts+(counts-1)/2)[inv]


def spearman(x, y):
    x, y = rank(x), rank(y)
    x, y = x-x.mean(), y-y.mean()
    den = np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/den) if den else None


def prepare(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    source = BASE / "runs/pilot20/plan.json"
    parent = json.loads(source.read_text())
    for asset in parent["assets"].values():
        if sha256_file(asset["path"]) != asset["sha256"]:
            raise RuntimeError("Parent asset differs from its verified hash")
    _, data, frozen = setup(parent["asset_root"])
    cases = []
    for old in parent["cases"]:
        target = target_from_id(data.events, old["target"]["event_id"])
        occurrences = trace_receptive_field(frozen.neighbor_finder, target, num_layers=2, num_neighbors=10)
        ids = sorted({r.event_id for r in occurrences})
        if not 1 <= len(ids) <= 240 or ids != old["support"]:
            raise RuntimeError("Native candidate trace differs from the original support")
        cases.append({"target": old["target"], "events": ids,
                      "occurrence_counts": dict(Counter(r.event_id for r in occurrences))})
    tracked = [HERE / "PROTOCOL.md", HERE / "gates.py", Path(__file__), BASE / "experiment.py",
               source, HERE.parents[1] / "src/sampling_cliff/model.py",
               HERE.parents[1] / "vendor/qiea/TGNNmodels/xgraph/models/ext/tgat/module.py",
               HERE.parents[1] / "vendor/qiea/TGNNmodels/xgraph/models/ext/tgat/graph.py"]
    lock = {"source": str(source.resolve()), "asset_root": parent["asset_root"], "assets": parent["assets"],
            "anchor": parent["anchor"], "cases": cases,
            "hashes": {str(p.resolve()): sha256_file(p) for p in tracked},
            "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__}}
    write_json(out / "plan.json", lock)
    print(json.dumps({"queries": len(cases), "candidate_counts": [len(c["events"]) for c in cases]}))


def locked(output):
    plan = json.loads((Path(output) / "plan.json").read_text())
    for path, digest in plan["hashes"].items():
        if sha256_file(path) != digest:
            raise RuntimeError(f"Locked source changed: {path}")
    for asset in plan["assets"].values():
        if sha256_file(asset["path"]) != asset["sha256"]:
            raise RuntimeError("Locked model/data changed")
    return plan


def score(output):
    out = Path(output); plan = locked(out)
    directory = out / "scores"
    directory.mkdir(exist_ok=False)
    _, data, frozen = setup(plan["asset_root"])
    rows = []
    start = time.perf_counter()
    for case in plan["cases"]:
        if time.perf_counter()-start > 1200:
            raise RuntimeError("Scoring wall-time budget exceeded")
        event_id = case["target"]["event_id"]
        target = target_from_id(data.events, event_id)
        events = case["events"]; n = len(events)
        baseline = frozen.logit(target)
        attention = attention_scores(frozen.model.atten_weights_list, events)
        timings = {}
        with MessageGates(frozen, target, events) as gated:
            t0 = time.perf_counter()
            value, gradient = gated.gradient(np.ones(n))
            timings["gradient"] = time.perf_counter()-t0
            if abs(value-baseline) > 1e-6:
                raise RuntimeError("All-one native identity failed")
            if gated.occurrences != {int(k):v for k,v in case["occurrence_counts"].items()}:
                raise RuntimeError("Gated occurrence mapping differs from independent trace")
            fd_rng = np.random.default_rng(SEED+event_id+2000000)
            direction = fd_rng.normal(size=n); direction /= np.linalg.norm(direction)
            unit = np.zeros(n); unit[np.argmax(np.abs(gradient))] = 1
            fd_checks = []
            for d in (unit, direction):
                fd = (gated.value(np.ones(n)+.001*d)-gated.value(np.ones(n)-.001*d))/.002
                derivative = float(gradient@d)
                error = abs(fd-derivative)
                passed = error <= .005+.05*abs(derivative)
                refinements = []
                if not passed:
                    for epsilon in (.0001, .00003):
                        refined = (gated.value(np.ones(n)+epsilon*d)-gated.value(np.ones(n)-epsilon*d))/(2*epsilon)
                        refined_error = abs(refined-derivative)
                        refinements.append({"epsilon": epsilon, "finite_difference": refined,
                                            "error": refined_error, "passed": refined_error <= .005+.05*abs(derivative)})
                    passed = all(r["passed"] for r in refinements)
                fd_checks.append({"autograd": derivative, "finite_difference": fd, "error": error,
                                  "refinements": refinements, "passed": passed})
                if not passed:
                    write_json(directory / f"{event_id}_failed_fd.json", fd_checks)
                    raise RuntimeError(f"Finite-difference check failed for {event_id}")
            contexts = np.random.default_rng(SEED+event_id).uniform(.9, 1.1, size=(16, n))
            t0 = time.perf_counter()
            gradients = np.array([gated.gradient(a)[1] for a in contexts])
            matrix = gradients.T@gradients/16
            eig, vec = np.linalg.eigh(matrix)
            activity = (vec[:, -2:]**2)@np.maximum(eig[-2:], 0)
            timings["shared_agop_and_mean"] = time.perf_counter()-t0
            t0 = time.perf_counter()
            ig_signed = np.array([gated.gradient(np.full(n, (i+.5)/64))[1] for i in range(64)]).mean(axis=0)
            zero = gated.value(np.zeros(n))
            timings["integrated_gradients"] = time.perf_counter()-t0
            forwards, backwards = gated.forwards, gated.backwards
        if frozen.model.ngh_finder is not frozen.neighbor_finder:
            raise RuntimeError("Native finder was not restored")
        random = np.random.default_rng(SEED+event_id+1000000).uniform(size=(32, n))
        scores = {"gradient": [np.abs(gradient).tolist()], "mean_gradient": [np.abs(gradients.mean(axis=0)).tolist()],
                  "agop_diagonal": [np.diag(matrix).tolist()], "agop_rank2": [activity.tolist()],
                  "integrated_gradients": [np.abs(ig_signed).tolist()], "attention_sum": [attention.tolist()],
                  "recent": [[float(data.events.iloc[e-1]["ts"]) for e in events]], "random": random.tolist()}
        row = {"event_id": event_id, "events": events, "full_logit": baseline, "all_one_error": abs(value-baseline),
               "finite_difference_checks": fd_checks, "gradient": gradient.tolist(),
               "contexts": contexts.tolist(), "context_gradients": gradients.tolist(), "agop": matrix.tolist(),
               "ig_signed": ig_signed.tolist(), "ig_zero_logit": zero,
               "ig_completeness_error": float(ig_signed.sum()-(baseline-zero)),
               "gated_forwards": forwards, "backwards": backwards, "timings": timings, "scores": scores}
        write_json(directory / f"{event_id}.json", row); rows.append(row)
        print(json.dumps({"scored": len(rows), "query": event_id, "events": n}), flush=True)
    if frozen.checkpoint_sha256 != plan["assets"]["checkpoint"]["sha256"]:
        raise RuntimeError("Checkpoint identity mismatch")
    write_json(out / "scores.json", {"cases": rows, "plan_sha256": sha256_file(out / "plan.json"),
                                    "seconds": time.perf_counter()-start})


def evaluate(output):
    out = Path(output); plan = locked(out)
    scored = json.loads((out / "scores.json").read_text())
    if scored["plan_sha256"] != sha256_file(out / "plan.json"):
        raise RuntimeError("Plan changed after scoring")
    if (out / "evaluation.json").exists():
        raise FileExistsError("Preserve existing evaluation")
    _, data, model = setup(plan["asset_root"])
    rows = []; calls = 0; start = time.perf_counter()
    for case, old in zip(plan["cases"], scored["cases"], strict=True):
        target = target_from_id(data.events, old["event_id"])
        events = case["events"]
        if events != old["events"]:
            raise RuntimeError("Method and evaluation candidate sets differ")
        support = set(events); cache = {}
        def native(deleted):
            nonlocal calls
            key = tuple(sorted(deleted))
            if key not in cache:
                if calls >= 6000 or time.perf_counter()-start > 1200:
                    raise RuntimeError("Native evaluation budget exceeded")
                cache[key] = model.logit(target, preserved_event_ids=support-set(key)); calls += 1
            return cache[key]
        baseline = native(())
        if abs(baseline-old["full_logit"]) > 1e-6:
            raise RuntimeError("Full-candidate native identity failed")
        signed = np.array([baseline-native((e,)) for e in events])
        effects = np.abs(signed)
        metrics = []
        for method, repetitions in old["scores"].items():
            correlations = [spearman(values, effects) for values in repetitions]
            valid = [v for v in correlations if v is not None]
            curves = []
            for fraction in (.1, .25, .5):
                count = max(1, int(np.ceil(fraction*len(events))))
                selections = []
                for values in repetitions:
                    order = sorted(range(len(events)), key=lambda i: (-values[i], events[i]))
                    chosen = [events[i] for i in order[:count]]
                    logit = native(chosen)
                    selections.append({"deleted": chosen, "logit": logit, "absolute_change": abs(baseline-logit)})
                curves.append({"fraction": fraction, "count": count, "mean_absolute_change": float(np.mean([s["absolute_change"] for s in selections])),
                               "selections": selections})
            metrics.append({"method": method, "spearman": float(np.mean(valid)) if valid else None,
                            "undefined_correlations": len(correlations)-len(valid), "curves": curves})
        rows.append({"event_id": target.event_id, "events": events, "full_logit": baseline,
                     "single_signed_effects": signed.tolist(), "metrics": metrics,
                     "native_sets": [{"deleted": list(d), "logit": value} for d,value in cache.items()]})
        print(json.dumps({"evaluated": len(rows), "query": target.event_id, "native_calls": calls}), flush=True)
    write_json(out / "evaluation.json", {"cases": rows, "native_calls": calls, "seconds": time.perf_counter()-start,
                                        "scores_sha256": sha256_file(out / "scores.json"),
                                        "plan_sha256": sha256_file(out / "plan.json")})


def audit(output):
    out = Path(output); plan = locked(out)
    result = json.loads((out / "evaluation.json").read_text())
    if result["scores_sha256"] != sha256_file(out / "scores.json") or result["plan_sha256"] != sha256_file(out / "plan.json"):
        raise RuntimeError("Scoring/plan changed after evaluation")
    _, data, model = setup(plan["asset_root"])
    maximum = 0.; calls = 0
    for case in result["cases"]:
        target = target_from_id(data.events, case["event_id"])
        support = set(case["events"])
        for row in case["native_sets"]:
            if not set(row["deleted"]) <= support:
                raise RuntimeError("Deletion outside shared candidate history")
            value = model.logit(target, preserved_event_ids=support-set(row["deleted"]))
            maximum = max(maximum, abs(value-row["logit"])); calls += 1
        for method in case["metrics"]:
            for curve in method["curves"]:
                if any(len(s["deleted"]) != curve["count"] for s in curve["selections"]):
                    raise RuntimeError("Explanation cardinality mismatch")
    status = {"passed": maximum <= 1e-6, "max_logit_error": maximum, "native_forward_calls": calls,
              "evaluation_sha256": sha256_file(out / "evaluation.json"), "separately_loaded_model": True}
    write_json(out / "audit.json", status)
    if not status["passed"]:
        raise RuntimeError("Independent native replay failed")
    print(json.dumps(status))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "score", "evaluate", "audit"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    {"prepare": prepare, "score": score, "evaluate": evaluate, "audit": audit}[args.action](args.output)
