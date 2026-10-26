"""Fixed entry point for every experiment node: executes benchmark/node.yaml.

Run command (identical for all nodes):
    uv run --locked --project benchmark python benchmark/run_node.py

Each run writes to a NEW directory ./bench_out (inside the run snapshot) and
never overwrites earlier runs. Tasks: build_plans, baselines, ours, replay,
summary. Heavy jobs run in a spawn process pool.
"""
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import multiprocessing as mp

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import yaml  # noqa: E402


def log(**kw):
    print(json.dumps(kw, default=str), flush=True)


# ----------------------------------------------------------------- workers
def _plan_job(spec):
    from bench import plan
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    began = time.time()
    cell = plan.build_cell(spec["setting"], spec["kind"], spec["dev_n"], spec["seed"])
    path = Path(spec["out"]) / f"{spec['setting']}__{spec['kind']}.json"
    path.write_text(json.dumps(cell))
    return {"job": "plan", "setting": spec["setting"], "kind": spec["kind"], "cases": len(cell["cases"]),
            "seconds": round(time.time() - began, 1)}


_RUNNERS = {}


def _explain_job(spec):
    """Run one method on one shard of cases; write JSONL; return a summary."""
    import torch
    torch.set_num_threads(1)
    from bench import baselines, paths
    dataset, backbone = paths.SETTINGS[spec["setting"]]
    key = (spec["method"], spec["variant"], spec["setting"], spec["kind"], spec["phi"])
    if key not in _RUNNERS:
        for k in [k for k in _RUNNERS if k[2] != spec["setting"]]:
            del _RUNNERS[k]
        if spec["family"] == "baseline":
            _RUNNERS[key] = baselines.BaselineRunner(spec["method"], dataset, backbone, spec["kind"], spec["phi"],
                                                     scratch=spec["scratch"], device=spec.get("device", "cpu"),
                                                     **spec.get("kwargs", {}))
        elif spec["method"] == "standalone":
            from bench import standalone_adapter
            _RUNNERS[key] = standalone_adapter.StandaloneRunner(spec["variant"], dataset, backbone, spec["kind"],
                                                                spec["phi"], **spec.get("kwargs", {}))
        else:
            from bench import ours
            _RUNNERS[key] = ours.OursRunner(spec["variant"], dataset, backbone, spec["kind"], spec["phi"],
                                            **spec.get("kwargs", {}))
    runner = _RUNNERS[key]
    out = Path(spec["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    began, n, errors = time.time(), 0, []
    import gc
    with out.open("w") as f:
        for case in spec["cases"]:
            _wait_for_ram(spec.get("min_free_ram_gb", 0))
            try:
                rec = runner.run_case(case)
                rec.update({"variant": spec["variant"], "phi": spec["phi"], "setting": spec["setting"],
                            "kind": spec["kind"], "split": case["split"]})
                f.write(json.dumps(rec, default=float) + "\n")
                f.flush()
                n += 1
            except Exception:
                errors.append({"case_id": case["case_id"], "error": traceback.format_exc()[-2000:]})
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if errors:
        out.with_suffix(".errors.json").write_text(json.dumps(errors, indent=1))
    return {"job": "explain", "out": spec["out"], "method": spec["variant"], "setting": spec["setting"], "kind": spec["kind"],
            "phi": spec["phi"], "shard": spec["shard"], "done": n, "errors": len(errors),
            "seconds": round(time.time() - began, 1)}


def _derived_variants(recs, cases):
    """Protocol-compliant floor-cap variants for round-cap baselines (GreeDy,
    PGExplainer): native explanation if within floor(phi*N), else the best set
    the method itself evaluated within the floor cap. T-GNNExplainer also gets a
    'best evaluated node within the floor cap' variant (stronger comparator)."""
    out = []
    for r in recs:
        m = r.get("method")
        best = r.get("best_evaluated_kept_within_floor_cap")
        if m in ("greedy", "pg"):
            cap = cases[r["case_id"]]["floor_caps"][str(float(r["phi"]))]
            d = dict(r, variant=r["variant"] + "_floor", method=m + "_floor", native_fidelity=None)
            if r["explanation_size"] > cap:
                if best is None:
                    continue
                d["kept"] = best
            out.append(d)
        elif m == "tgnnex" and best is not None:
            out.append(dict(r, variant=r["variant"] + "_best", method="tgnnex_best", kept=best, native_fidelity=None))
        # protocol-budget truncation: methods that natively spend more than 500 full forwards are
        # also scored by the best set they evaluated within the floor cap in their first 500
        b500 = r.get("best_evaluated_kept_within_floor_cap_first500", "absent")
        if b500 != "absent" and "budget_seconds" not in r and m not in ("cody",):
            cap = cases[r["case_id"]]["floor_caps"][str(float(r["phi"]))]
            # native explanation if within 500 forwards and the floor cap, else the truncated best
            use_best = (r.get("full_forward_calls") or 0) > 500 or r["explanation_size"] > cap
            if not use_best or b500 is not None:
                out.append(dict(r, variant=r["variant"] + "_t500", method=m + "_t500",
                                kept=b500 if use_best else r["kept"], native_fidelity=None))
    return out


def _replay_job(spec):
    from bench import replay, plan
    recs = [json.loads(l) for p in spec["files"] for l in Path(p).read_text().splitlines() if l.strip()]
    cases = {c["case_id"]: c for c in plan.load_plan(spec["setting"], spec["kind"], Path(spec["plans"]))["cases"]}
    for extra in ("plans_h2", "plans_h3"):
        h = HERE / extra / f"{spec['setting']}__{spec['kind']}.json"
        if h.exists():
            cases.update({c["case_id"]: c for c in json.loads(h.read_text())["cases"]})
    recs += _derived_variants(recs, cases)
    rows = replay.replay_records(spec["setting"], spec["kind"], recs, cases)
    for r, rec in zip(rows, recs):
        r.update({"variant": rec["variant"], "setting": spec["setting"], "kind": spec["kind"], "split": rec["split"]})
    Path(spec["out"]).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return {"job": "replay", "setting": spec["setting"], "kind": spec["kind"], "records": len(rows),
            "max_claim_error": max([r["claim_error"] for r in rows if r["claim_error"] is not None], default=0.0)}


# ------------------------------------------------------------------ tasks
def _pool(workers, max_tasks=None):
    # maxtasksperchild recycles worker processes so fragmented memory returns to the OS
    return mp.get_context("spawn").Pool(workers, maxtasksperchild=max_tasks)


def _free_ram_gb():
    """Free physical RAM in GB (Windows GlobalMemoryStatusEx); None if unavailable."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 30
    except Exception:
        return None


def _wait_for_ram(min_gb):
    """Pause a job until at least min_gb of RAM is free (protects the desktop)."""
    if not min_gb:
        return
    while True:
        free = _free_ram_gb()
        if free is None or free >= min_gb:
            return
        time.sleep(15)


def task_build_plans(t, out):
    from bench import paths, plan
    d = out / "plans"
    d.mkdir(parents=True)
    jobs = [{"setting": s, "kind": k, "dev_n": t.get("dev_n", 30), "seed": plan.DEV_SEED + 97 * i, "out": str(d)}
            for i, (s, k) in enumerate((s, k) for s in t.get("settings", paths.SETTINGS) for k in t.get("kinds", paths.TYPES))]
    with _pool(t.get("workers", 8)) as pool:
        for r in pool.imap_unordered(_plan_job, jobs):
            log(**r)
    lock = {"rule": plan.__doc__, "cells": {}}
    for p in sorted(d.glob("*.json")):
        cell = json.loads(p.read_text())
        cases = cell["cases"]
        lock["cells"][p.stem] = {
            "sha256": plan.digest(cell), "n_dev": sum(c["split"] == "dev" for c in cases),
            "n_heldout": sum(c["split"] == "heldout" for c in cases),
            "heldout_ids": [c["case_id"] for c in cases if c["split"] == "heldout"],
            "all_correct": all(c["correct_prediction"] for c in cases),
            "max_identity_error": max(c["candidate_identity_error"] for c in cases),
            "native_hops_all_identical": all(c.get("native_hops_identical", True) for c in cases),
            "max_candidates": max(c["n_candidates"] for c in cases)}
    (out / "plans_lock.json").write_text(json.dumps(lock, indent=1))
    for k, v in lock["cells"].items():
        log(cell=k, **{a: b for a, b in v.items() if a != "heldout_ids"})


def _heldout2_job(spec):
    from bench import plan
    cell = plan.build_heldout2(spec["setting"], spec["kind"], spec["n"], spec["seed"])
    Path(spec["out"], f"{spec['setting']}__{spec['kind']}.json").write_text(json.dumps(cell))
    return {"job": "heldout2", "setting": spec["setting"], "kind": spec["kind"], "cases": len(cell["cases"])}


def task_build_heldout2(t, out):
    from bench import paths, plan
    d = out / "plans_h2"
    d.mkdir(parents=True)
    cells = [(s, k) for s in t.get("settings", paths.SETTINGS) for k in t.get("kinds", paths.TYPES)]
    jobs = [{"setting": s, "kind": k, "n": t.get("n", 100), "seed": plan.HELDOUT2_SEED + 131 * i, "out": str(d)}
            for i, (s, k) in enumerate(cells)]
    with _pool(t.get("workers", 2)) as pool:
        for r in pool.imap_unordered(_heldout2_job, jobs):
            log(**r)
    lock = {"rule": plan.build_heldout2.__doc__, "cells": {}}
    for p in sorted(d.glob("*.json")):
        cell = json.loads(p.read_text())
        cases = cell["cases"]
        lock["cells"][p.stem] = {"sha256": plan.digest(cell), "n_heldout2": len(cases),
                                 "heldout2_ids": [c["case_id"] for c in cases],
                                 "all_correct": all(c["correct_prediction"] for c in cases),
                                 "max_identity_error": max(c["candidate_identity_error"] for c in cases),
                                 "max_candidates": max(c["n_candidates"] for c in cases)}
    (out / "plans_h2_lock.json").write_text(json.dumps(lock, indent=1))
    for k, v in lock["cells"].items():
        log(cell=k, **{a: b for a, b in v.items() if a != "heldout2_ids"})


def _heldout3_job(spec):
    from bench import plan
    cell = plan.build_heldout3(spec["setting"], spec["kind"], spec["n"], spec["seed"])
    Path(spec["out"], f"{spec['setting']}__{spec['kind']}.json").write_text(json.dumps(cell))
    return {"job": "heldout3", "setting": spec["setting"], "kind": spec["kind"], "cases": len(cell["cases"])}


def task_build_heldout3(t, out):
    from bench import paths, plan
    d = out / "plans_h3"
    d.mkdir(parents=True)
    cells = [(s, k) for s in t.get("settings", paths.SETTINGS) for k in t.get("kinds", paths.TYPES)]
    jobs = [{"setting": s, "kind": k, "n": t.get("n", 100), "seed": plan.HELDOUT3_SEED + 131 * i, "out": str(d)}
            for i, (s, k) in enumerate(cells)]
    with _pool(t.get("workers", 2)) as pool:
        for r in pool.imap_unordered(_heldout3_job, jobs):
            log(**r)
    lock = {"rule": plan.build_heldout3.__doc__, "cells": {}}
    for p in sorted(d.glob("*.json")):
        cell = json.loads(p.read_text())
        cases = cell["cases"]
        lock["cells"][p.stem] = {"sha256": plan.digest(cell), "n_heldout3": len(cases),
                                 "heldout3_ids": [c["case_id"] for c in cases],
                                 "all_correct": all(c["correct_prediction"] for c in cases),
                                 "max_identity_error": max(c["candidate_identity_error"] for c in cases),
                                 "max_candidates": max(c["n_candidates"] for c in cases)}
    (out / "plans_h3_lock.json").write_text(json.dumps(lock, indent=1))
    for k, v in lock["cells"].items():
        log(cell=k, **{a: b for a, b in v.items() if a != "heldout3_ids"})


def _plans_dir(t, out):
    return (out / "plans") if t.get("plans") == "run" else (HERE / "plans")


def _cases(t, out, setting, kind):
    from bench import plan
    split = t["split"]
    if split == "heldout2":
        cell = plan.load_plan(setting, kind, HERE / "plans_h2")
        lock2 = json.loads((HERE / "plans_h2_lock.json").read_text())
        assert plan.digest(cell) == lock2["cells"][f"{setting}__{kind}"]["sha256"], "heldout2 plan differs from lock"
    elif split == "heldout3":
        cell = plan.load_plan(setting, kind, HERE / "plans_h3")
        lock3 = json.loads((HERE / "plans_h3_lock.json").read_text())
        assert plan.digest(cell) == lock3["cells"][f"{setting}__{kind}"]["sha256"], "heldout3 plan differs from lock"
    else:
        cell = plan.load_plan(setting, kind, _plans_dir(t, out))
    cases = [c for c in cell["cases"] if c["split"] == split]
    if split == "heldout":
        lock = json.loads((HERE / "plans_lock.json").read_text())
        assert plan.digest(cell) == lock["cells"][f"{setting}__{kind}"]["sha256"], "plan differs from lock"
    if "limit" in t:
        cases = cases[: t["limit"]]
    return cases


def task_explain(t, out, family):
    from bench import paths
    specs = []
    for s in t.get("settings", list(paths.SETTINGS)):
        for k in t.get("kinds", list(paths.TYPES)):
            cases = _cases(t, out, s, k)
            for phi in t.get("phis", [0.2]):
                for m in t["methods"]:
                    name, method, kwargs = (m, m, {}) if isinstance(m, str) else (m["name"], m.get("method", m["name"]), m.get("kwargs", {}))
                    if isinstance(kwargs.get("time_budget"), dict) and kwargs["time_budget"].get("run_dir") == "@out":
                        # wall-clock budgets read from this run's own records of our method
                        kwargs = dict(kwargs, time_budget=dict(kwargs["time_budget"], run_dir=str(out)))
                    if method in ("cody",) and k.startswith("fac"):
                        continue
                    if "only_kinds" in (m if isinstance(m, dict) else {}) and k not in m["only_kinds"]:
                        continue
                    sh = t.get("shard", 10)
                    mcases = cases[: m["limit"]] if isinstance(m, dict) and "limit" in m else cases
                    for i in range(0, len(mcases), sh):
                        specs.append({"family": family, "method": method, "variant": name, "kwargs": kwargs,
                                      "setting": s, "kind": k, "phi": float(phi), "shard": i // sh,
                                      "cases": mcases[i:i + sh], "scratch": str(out / "scratch"),
                                      "device": t.get("device", "cpu"),
                                      "min_free_ram_gb": t.get("min_free_ram_gb", 0),
                                      "out": str(out / "runs" / name / f"{s}__{k}__phi{phi}" /
                                                 (f"shard{i // sh:03d}.jsonl" if t["split"] == "dev"
                                                  else f"shard{i // sh:03d}_{t['split']}.jsonl"))})
    order = {"tgnnex": 0}
    specs.sort(key=lambda x: (x["setting"], order.get(x["method"], 1)))
    log(task=family, jobs=len(specs), cases=sum(len(x["cases"]) for x in specs))
    # Resume: copy (never move/modify) completed shards with identical case ids from
    # earlier runs of the same node; deterministic methods only (all baselines and ours).
    import shutil
    reused, todo = 0, []
    for sp in specs:
        rel = Path(sp["out"]).relative_to(out)
        hit = None
        for d in t.get("resume_from", []):
            src = Path(d) / rel
            if src.exists() and not src.with_suffix(".errors.json").exists():
                try:   # a shard cut off by a cancel may end in a partial line
                    ids = [json.loads(l)["case_id"] for l in src.read_text().splitlines() if l.strip()]
                except (ValueError, KeyError):
                    continue
                if ids == [c["case_id"] for c in sp["cases"]]:
                    hit = src
                    break
        if hit is None:
            todo.append(sp)
        else:
            Path(sp["out"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(hit, sp["out"])
            reused += 1
    log(task=family, reused_shards=reused, remaining_jobs=len(todo), resume_from=t.get("resume_from", []))
    specs = todo
    # Supervised pool: if worker processes can no longer be (re)started (e.g. the OS blocks the
    # interpreter) or a shard stalls, the pool is rebuilt for the unfinished shards instead of
    # hanging; after 3 failed rebuilds the task fails loudly.
    stall = float(t.get("stall_timeout_s", 2400))
    pending = {sp["out"]: sp for sp in specs}
    for attempt in range(4):
        if not pending:
            break
        pool = _pool(t.get("workers", 12), t.get("max_tasks_per_child"))
        try:
            it = pool.imap_unordered(_explain_job, list(pending.values()))
            for _ in range(len(pending)):
                r = it.next(timeout=stall)
                pending.pop(r.get("out"), None)
                log(**{k: v for k, v in r.items() if k != "out"}, free_ram_gb=round(_free_ram_gb() or -1, 1))
        except Exception as e:      # TimeoutError (stall) or a broken pool
            log(task=family, pool_failure=repr(e)[:300], attempt=attempt, unfinished=len(pending))
        finally:
            pool.terminate()
            pool.join()
    if pending:
        raise RuntimeError(f"{len(pending)} shards unfinished after pool rebuilds")


def task_replay(t, out):
    from bench import paths
    groups = {}
    for p in sorted((out / "runs").rglob("*.jsonl")):
        setting, kind, _ = p.parent.name.split("__")
        groups.setdefault((setting, kind), []).append(str(p))
    d = out / "replay"
    d.mkdir(exist_ok=True)
    jobs = [{"setting": s, "kind": k, "files": files, "plans": str(_plans_dir(t, out)),
             "out": str(d / f"{s}__{k}.jsonl")} for (s, k), files in groups.items()]
    with _pool(t.get("workers", 8)) as pool:
        for r in pool.imap_unordered(_replay_job, jobs):
            log(**r)


def task_summary(t, out):
    from bench import summarize
    summarize.write(out, t)


def main():
    cfg = yaml.safe_load(Path(os.environ.get("BENCH_NODE", HERE / "node.yaml")).read_text())
    out = Path(os.environ.get("BENCH_OUT", "bench_out")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    import torch
    log(node=cfg.get("node"), output=str(out), python=sys.version, platform=platform.platform(),
        torch=torch.__version__, cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
        assets=os.environ.get("BENCH_ASSETS", "default"), config=cfg)
    began = time.time()
    for t in cfg["tasks"]:
        log(task_start=t["name"], spec={k: v for k, v in t.items() if k != "name"})
        t0 = time.time()
        if t["name"] == "build_plans":
            task_build_plans(t, out)
        elif t["name"] == "build_heldout2":
            task_build_heldout2(t, out)
        elif t["name"] == "build_heldout3":
            task_build_heldout3(t, out)
        elif t["name"] in ("baselines", "ours"):
            task_explain(t, out, "baseline" if t["name"] == "baselines" else "ours")
        elif t["name"] == "replay":
            task_replay(t, out)
        elif t["name"] == "summary":
            task_summary(t, out)
        else:
            raise ValueError(t["name"])
        log(task_done=t["name"], seconds=round(time.time() - t0, 1))
    log(node_done=cfg.get("node"), seconds=round(time.time() - began, 1), output=str(out))


if __name__ == "__main__":
    main()
