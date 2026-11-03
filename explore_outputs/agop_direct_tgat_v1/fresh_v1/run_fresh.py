"""A bounded prospective query split and matched-gradient-budget check."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(PARENT))
from run import (SEED, setup, target_from_id, trace_receptive_field, sha256_file,
                 write_json, locked, evaluate, audit, MessageGates, spearman)


def recovered_ids(value):
    result = set()
    def add(item):
        if isinstance(item, (int, float)) and not isinstance(item, bool) and np.isfinite(item) and int(item) == item and item > 0:
            result.add(int(item))
    def walk(item):
        if isinstance(item, dict):
            for key, child in item.items():
                lower = key.lower()
                if lower in {"event_id", "target_event_id", "target_id", "target_idx", "query_id", "query_event_id"}:
                    add(child)
                if isinstance(child, list) and (lower.endswith("target_ids") or lower in {"target_ids", "query_ids", "selected_target_ids", "event_ids"}):
                    for number in child: add(number)
                if lower in {"target", "query", "target_event"} and isinstance(child, list) and len(child) == 4:
                    add(child[-1])
                walk(child)
        elif isinstance(item, list):
            for child in item: walk(child)
    walk(value)
    return result


def prepare(output):
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    oldpath = PARENT / "runs/development20_fdchecked/plan.json"
    parent = json.loads(oldpath.read_text())
    for asset in parent["assets"].values():
        if sha256_file(asset["path"]) != asset["sha256"]:
            raise RuntimeError("Original model/data asset changed")
    listed = subprocess.check_output(["rg", "--files", "explore_outputs", "benchmark", "-g", "*plan*.json",
            "-g", "*selection*.json", "-g", "*target*.json", "-g", "*manifest*.json"], cwd=ROOT, text=True).splitlines()
    excluded = {c["target"]["event_id"] for c in parent["cases"]}
    inventory = []
    for relative in sorted(listed):
        path = ROOT / relative
        if HERE in path.parents:
            continue
        parsed = json.loads(path.read_text())
        ids = recovered_ids(parsed); excluded.update(ids)
        inventory.append({"path": str(path), "sha256": sha256_file(path), "recovered_id_count": len(ids)})
    _, data, frozen = setup(parent["asset_root"])
    first = int(len(data.events)*.85)+1
    eligible = np.array([e for e in range(first, len(data.events)+1) if e not in excluded])
    pool = np.random.default_rng(20261028).choice(eligible, size=100, replace=False)
    cases, skipped = [], []
    for event_id in pool:
        target = target_from_id(data.events, int(event_id))
        trace = trace_receptive_field(frozen.neighbor_finder, target, num_layers=2, num_neighbors=10)
        if len({r.event_id for r in trace if r.depth == 1}) < 8:
            skipped.append(int(event_id)); continue
        events = sorted({r.event_id for r in trace})
        if len(events) > 240:
            raise RuntimeError("Candidate-history budget exceeded")
        cases.append({"target": asdict(target), "events": events,
                      "occurrence_counts": dict(Counter(r.event_id for r in trace))})
        if len(cases) == 20: break
    if len(cases) != 20:
        raise RuntimeError("Insufficient structurally eligible new queries")
    manifest = {"files": inventory, "excluded_ids": sorted(excluded), "candidate_stream": pool.tolist(),
                "structurally_skipped": skipped, "parser_gaps": [], "fresh_targets": [c["target"]["event_id"] for c in cases]}
    write_json(out / "target_inventory.json", manifest)
    tracked = [HERE / "PROTOCOL.md", Path(__file__), PARENT / "run.py", PARENT / "gates.py",
               PARENT.parent / "agop_event_selection_v1/experiment.py", oldpath, out / "target_inventory.json"]
    hashes = {str(p.resolve()): sha256_file(p) for p in tracked}
    hashes.update({row["path"]:row["sha256"] for row in inventory})
    for path,digest in parent["hashes"].items():
        if path not in hashes: hashes[path] = digest
    # The parent's protocol itself is unchanged and remains part of provenance.
    plan = {"asset_root": parent["asset_root"], "assets": parent["assets"], "anchor": parent["anchor"],
            "cases": cases, "hashes": hashes, "target_selection_seed": 20261028,
            "previous_development_targets": [c["target"]["event_id"] for c in parent["cases"]]}
    write_json(out / "plan.json", plan)
    print(json.dumps({"fresh_targets": manifest["fresh_targets"], "inventory_files": len(inventory),
                      "excluded_ids": len(excluded), "eligible_test_ids": len(eligible)}))


def score(output):
    out = Path(output); plan = locked(out)
    directory = out / "scores"; directory.mkdir(exist_ok=False)
    _, data, frozen = setup(plan["asset_root"])
    rows = []; start = time.perf_counter()
    for case in plan["cases"]:
        if time.perf_counter()-start > 1200: raise RuntimeError("Scoring wall-time budget exceeded")
        target = target_from_id(data.events, case["target"]["event_id"])
        events = case["events"]; n = len(events); baseline = frozen.logit(target)
        with MessageGates(frozen, target, events) as gated:
            t0 = time.perf_counter(); value, gradient = gated.gradient(np.ones(n)); point_seconds = time.perf_counter()-t0
            if abs(value-baseline) > 1e-6: raise RuntimeError("All-one identity failed")
            if gated.occurrences != {int(k):v for k,v in case["occurrence_counts"].items()}:
                raise RuntimeError("Occurrence mapping failed")
            rng = np.random.default_rng(SEED+target.event_id+2000000)
            direction = rng.normal(size=n); direction /= np.linalg.norm(direction)
            unit = np.zeros(n); unit[np.argmax(abs(gradient))] = 1
            checks = []
            for d in (unit, direction):
                expected = float(gradient@d)
                fd = (gated.value(np.ones(n)+.001*d)-gated.value(np.ones(n)-.001*d))/.002
                tolerance = .005+.05*abs(expected); passed = abs(fd-expected) <= tolerance
                refined = []
                if not passed:
                    for epsilon in (.0001, .00003):
                        observed = (gated.value(np.ones(n)+epsilon*d)-gated.value(np.ones(n)-epsilon*d))/(2*epsilon)
                        refined.append({"epsilon":epsilon,"finite_difference":observed,"passed":abs(observed-expected)<=tolerance})
                    passed = all(r["passed"] for r in refined)
                checks.append({"autograd":expected,"finite_difference":fd,"refinements":refined,"passed":passed})
                if not passed:
                    write_json(directory / f"{target.event_id}_failed_fd.json", checks)
                    raise RuntimeError("Derivative validation failed; retain the query and failed run")
            contexts = np.random.default_rng(SEED+target.event_id).uniform(.9,1.1,(16,n))
            t0 = time.perf_counter(); gradients = np.array([gated.gradient(a)[1] for a in contexts]); shared_seconds = time.perf_counter()-t0
            scores = {"gradient":[abs(gradient).tolist()],
                      "mean_gradient":[abs(gradients.mean(axis=0)).tolist()],
                      "mean_abs_gradient":[abs(gradients).mean(axis=0).tolist()],
                      "agop_diagonal":[(gradients**2).mean(axis=0).tolist()]}
            forwards, backwards = gated.forwards, gated.backwards
        if frozen.model.ngh_finder is not frozen.neighbor_finder: raise RuntimeError("Finder restoration failed")
        row = {"event_id":target.event_id,"events":events,"full_logit":baseline,"all_one_error":abs(value-baseline),
               "gradient":gradient.tolist(),"contexts":contexts.tolist(),"context_gradients":gradients.tolist(),
               "finite_difference_checks":checks,"gated_forwards":forwards,"backwards":backwards,
               "point_seconds":point_seconds,"shared_context_seconds":shared_seconds,"scores":scores}
        write_json(directory / f"{target.event_id}.json",row); rows.append(row)
        print(json.dumps({"scored":len(rows),"query":target.event_id,"events":n}),flush=True)
    write_json(out / "scores.json",{"cases":rows,"plan_sha256":sha256_file(out / "plan.json"),"seconds":time.perf_counter()-start})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("action",choices=("prepare","score","evaluate","audit")); parser.add_argument("--output",required=True)
    args=parser.parse_args(); {"prepare":prepare,"score":score,"evaluate":evaluate,"audit":audit}[args.action](args.output)
