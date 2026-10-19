"""Run unchanged native baseline functions on the frozen ten-target plan."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch

from common import HERE, SOURCE, inputs, load, native_module, sha256, verify_copy, write_json


def run(args):
    plan_file = Path(args.plan).resolve()
    plan = json.loads(plan_file.read_text())
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(plan["seed"])
    random.seed(plan["seed"])
    verify_copy()
    cfg, events, model, explainer, checkpoint = load(plan["dataset"])
    assert sha256(checkpoint) == plan["checkpoint_sha256"]
    assert sha256(HERE / "COPY_MANIFEST.json") == plan["copy_manifest_sha256"]
    assert sha256(plan_file.parent / "targets.json") == plan["targets_sha256"]
    for name in ("seed", "factual", "existed", "sparse_ratio", "n_trials", "QIEA_agents", "func_index"):
        setattr(cfg, name, plan[name])
    module_names = {"qiea": "QIEA-TGX_run.py", "greedy": "GreeDy_run.py", "random": "random_run.py"}
    module = native_module(module_names[args.method]) if args.method in module_names else None
    targets = np.asarray([case["target"] for case in plan["cases"]])
    manifest = {"status": "RUNNING", "method": args.method, "plan_sha256": sha256(plan_file),
                "checkpoint_sha256": sha256(checkpoint), "source_commit": "8793d95bacd39881ca66ca45cdea90b1c272968f",
                "runner_sha256": sha256(__file__), "bootstrap_sha256": sha256(HERE / "common.py"),
                "planned_targets": len(targets), "operation": "deletion_only", "results": []}
    if args.method == "ours":
        manifest["ours_sha256"] = sha256(HERE / "ours.py")
    write_json(out / "manifest.json", manifest)
    try:
        np.random.seed(plan["seed"])
        with torch.no_grad():
            for j, case in enumerate(plan["cases"]):
                began = time.monotonic()
                candidate_set = set(case["candidates"])
                native_get_prob = model.get_prob
                calls = []

                def recorded(*a, **kw):
                    value = native_get_prob(*a, **kw)
                    kept = kw.get("edge_idx_preserve_list")
                    if isinstance(kept, (list, np.ndarray)) and not kw.get("logit", False):
                        kept = set(map(int, kept))
                        if kept.issubset(candidate_set):
                            calls.append({"deleted": sorted(candidate_set-kept), "probability": float(value[0])})
                    return value

                model.get_prob = recorded
                debug = io.StringIO()
                try:
                    with contextlib.redirect_stdout(debug):
                        if args.method == "qiea":
                            result, n, p0, loops, _ = module.EA(
                                explainer, model, 0, 0, targets, events.copy(), j, 1,
                                cfg, 0, cfg.seed, [cfg.QIEA_agents, int(cfg.n_trials/cfg.QIEA_agents)], cfg.func_index)
                            raw = {"result": list(map(float, result)), "loops": loops}
                            native_size, p_final = int(result[2]), float(p0)-float(result[1])
                        elif args.method == "greedy":
                            result, n, p0, _, loops, _ = module.greedy_run(
                                events, model, targets, j, time.time(), 0, 1,
                                cfg.sparse_ratio, cfg, explainer)
                            raw = {"result": result, "loops": loops}
                            native_size, p_final = int(result[-1][2]), float(p0)-float(result[-1][1])
                        elif args.method == "random":
                            result = module.random_run_sp(events, model, targets, j, 0, 1,
                                                         cfg.sparse_ratio, cfg, explainer, cfg.n_trials)
                            _, fidelity, native_size, n, p_final, p0, loops = result
                            raw = {"result": list(map(float, result[:-1])), "loops": loops}
                        elif args.method == "ours":
                            from ours import explain
                            deleted, detail = explain(model, case)
                            n, p0 = len(candidate_set), case["p_full"]
                            # Persist selection before any joint native evaluation.
                            write_json(out / f"selection_{j:02d}.json", {"deleted": deleted, "audit": detail})
                            kept = sorted(candidate_set-set(deleted))
                            p_final = float(model.get_prob(*inputs(case["target"]), edge_idx_preserve_list=kept)[0])
                            native_size = len(deleted)
                            raw = {"audit": detail}
                        else:
                            raise ValueError(args.method)
                finally:
                    model.get_prob = native_get_prob
                    (out / f"native_{j:02d}.log").write_text(debug.getvalue())
                assert n == len(candidate_set)
                assert abs(float(p0)-case["p_full"]) < 1e-6
                if args.method != "ours":
                    assert set(explainer.candidate_events) == candidate_set
                matches = [c for c in calls if len(c["deleted"]) == native_size and abs(c["probability"]-p_final) < 1e-6]
                assert matches, (j, "native returned output has no matching evaluated deletion set")
                selected = matches[0]
                # A fresh native forward verifies the saved explanation, not just its metric.
                replay = float(model.get_prob(*inputs(case["target"]),
                               edge_idx_preserve_list=sorted(candidate_set-set(selected["deleted"])))[0])
                assert abs(replay-p_final) < 1e-6
                budget = case["qiea_budget"]
                if args.method == "greedy":
                    budget = max(1, int(round(len(candidate_set)*cfg.sparse_ratio)))
                assert native_size <= budget, (j, native_size, budget)
                row = {"row_index": j, "event_id": int(case["target"][3]), "candidate_count": n,
                       "deleted": selected["deleted"], "deletion_count": native_size,
                       "native_budget": budget, "p_full": float(p0), "p_deleted": replay,
                       "fidelity_pp": 100*(float(p0)-replay), "flipped": replay < 0.5,
                       "replay_error": abs(replay-p_final), "recorded_candidate_model_calls": len(calls),
                       "seconds": time.monotonic()-began}
                # Native trace includes NumPy scalar types and string masks.
                (out / f"native_{j:02d}.json").write_text(json.dumps(
                    raw, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist()) + "\n")
                write_json(out / f"evaluations_{j:02d}.json", calls)
                write_json(out / f"result_{j:02d}.json", row)
                manifest["results"].append(row)
                write_json(out / "manifest.json", manifest)
                print(json.dumps({"method": args.method, "completed": j+1, "total": len(targets),
                                  "seconds": row["seconds"]}), flush=True)
        manifest["status"] = "COMPLETE"
        manifest["mean_fidelity_pp"] = float(np.mean([r["fidelity_pp"] for r in manifest["results"]]))
        manifest["mean_deletions"] = float(np.mean([r["deletion_count"] for r in manifest["results"]]))
    except BaseException:
        manifest["status"] = "FAILED"
        (out / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=["qiea", "greedy", "random", "ours"], required=True)
    run(parser.parse_args())
