"""Mechanical independence checks for the standalone CancellationExplainer (bench/standalone).

1. Static import closure of bench.standalone (AST walk over repository modules; external packages listed).
2. Import guard: a sys.meta_path finder that raises on any forbidden module, plus an audit hook that raises on
   opening explainer checkpoints; then the standalone method explains dev cases through the benchmark adapter.
3. Runtime trace: sys.setprofile records every (module, function) executed during those cases; forbidden ones fail.

Usage (repo root): uv run --locked --project benchmark python benchmark/tools/independence_checks.py \
    --out DIR [--cases tgat_wiki:cf_existed:0 tgn_wiki:fac_nonexisted:0 ...] [--kwargs-cf JSON] [--kwargs-fac JSON]
Exit code 0 only if every check passes. Writes static_closure.json, trace.json, report.json into DIR.
"""
import argparse
import ast
import importlib.abc
import json
import os
import pathlib
import re
import sys

BENCH = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))

# Forbidden: QIEA-TGX(+) search code and runners, every other explainer's search/evaluation code and checkpoints,
# and the QIEA-based CGS modules of this repository.
FORBIDDEN_MODULES = [
    r"^functions(\.|$)",                    # QIEA_func.py, GA_func.py (QIEA-TGX(+) / GA-TGX search)
    r"(^|\.)[A-Za-z0-9_\-]*_run(_all|_shard)?$",   # QIEA-TGX_run, GA-TGX_run, GreeDy_run, PGEx_run, TGNNEx_run, random_run
    r"^tgnnexplainer\.(method|evaluation)(\.|$)",  # T-GNNExplainer / PGExplainer search and evaluators
    r"(^|\.)(cody|CoDy|tempme|TempME|tgnnshap|TGNNSHAP)(\.|$)",
    r"^bench\.(ours|screened_plus|baselines|cody_adapter)$",
]
FORBIDDEN_FUNCTIONS = {"_observe", "_phase_s", "_banzhaf_prior", "_draw_caps", "run_phase_p", "EA", "GA",
                       "greedy_run", "random_run_sp", "pg_run", "one_process"}
FORBIDDEN_PATHS = [r"explainer_ckpts", r"[\\/]mcts[\\/]", r"QIEA_func", r"GA_func"]


def is_forbidden_module(name):
    return any(re.search(p, name) for p in FORBIDDEN_MODULES)


# --------------------------------------------------------------------------- 1. static closure
def static_closure(root_pkg="bench.standalone"):
    seen, todo, external = set(), [root_pkg], set()
    while todo:
        mod = todo.pop()
        if mod in seen:
            continue
        seen.add(mod)
        rel = mod.replace(".", "/")
        path = BENCH / (rel + ".py")
        if not path.exists():
            path = BENCH / rel / "__init__.py"
        if not path.exists():
            external.add(mod)
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        pkg = mod if path.name == "__init__.py" else mod.rsplit(".", 1)[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("bench"):
                        todo.append(a.name)
                    else:
                        external.add(a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = pkg.split(".")
                    base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                    target = ".".join(base + ([node.module] if node.module else []))
                    if node.module is None:
                        for a in node.names:
                            todo.append(target + "." + a.name)
                    else:
                        todo.append(target)
                elif node.module.startswith("bench"):
                    todo.append(node.module)
                else:
                    external.add(node.module.split(".")[0])
    repo = sorted(m for m in seen if m not in external)
    return {"repository_modules": repo, "external_packages": sorted({e.split(".")[0] for e in external}),
            "forbidden_in_closure": [m for m in repo if is_forbidden_module(m)]}


# --------------------------------------------------------------------------- 2. import guard
class Guard(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.blocked = []

    def find_spec(self, name, path=None, target=None):
        if is_forbidden_module(name):
            self.blocked.append(name)
            raise ImportError(f"independence guard: forbidden module {name!r}")
        return None


def audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0])
        if any(re.search(f, p) for f in FORBIDDEN_PATHS):
            raise PermissionError(f"independence guard: forbidden file {p!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="+", default=["tgat_wiki:cf_existed:0", "tgat_wiki:fac_existed:0",
                                                    "tgn_wiki:cf_nonexisted:0", "tgn_wiki:fac_nonexisted:0"])
    ap.add_argument("--kwargs-cf", default='{"scorer":"packets","phases":"EC","canon":1,"fast_tgn":1,"tgn_pairs":1,'
                                           '"tgn_bidir":2,"mobius":1,"c_capswap":1}')
    ap.add_argument("--kwargs-fac", default='{"scorer":"packets","phases":"EC","canon":1,"bidir":1,"density_feats":1,'
                                            '"fast_tgn":1,"tgn_pairs":1,"tgn_bidir":2,"mobius":1,"allow_empty":1,"c_capswap":1}')
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    closure = static_closure()
    (out / "static_closure.json").write_text(json.dumps(closure, indent=1))
    report["static_ok"] = not closure["forbidden_in_closure"]
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    guard = Guard()
    sys.meta_path.insert(0, guard)
    sys.addaudithook(audit)
    from bench import paths, plan, standalone_adapter   # adapter = benchmark glue (host) + the standalone package
    executed = {}

    def prof(frame, event, arg):
        if event == "call":
            code = frame.f_code
            mod = frame.f_globals.get("__name__", "?")
            key = f"{mod}:{code.co_name}"
            executed[key] = executed.get(key, 0) + 1

    results = []
    for spec in a.cases:
        setting, kind, idx = spec.split(":")
        ds, bb = paths.SETTINGS[setting]
        kw = json.loads(a.kwargs_fac if kind.startswith("fac") else a.kwargs_cf)
        kw.update({"device": a.device, "native_device": a.device})
        case = [c for c in plan.load_plan(setting, kind)["cases"] if c["split"] == "dev"][int(idx)]
        runner = standalone_adapter.StandaloneRunner("independence_check", ds, bb, kind, 0.2, **kw)
        sys.setprofile(prof)
        try:
            rec = runner.run_case(case)
        finally:
            sys.setprofile(None)
        results.append({"case": case["case_id"], "objective": rec["best_objective_logit"],
                        "forwards": rec["full_forward_calls"], "size": rec["explanation_size"]})
    mods = sorted({k.split(":")[0] for k in executed})
    bad_mods = [m for m in mods if is_forbidden_module(m)]
    bad_funcs = sorted(k for k in executed if k.split(":")[1] in FORBIDDEN_FUNCTIONS)
    loaded = sorted(sys.modules)
    (out / "trace.json").write_text(json.dumps({"executed": executed, "modules_executed": mods}, indent=1))
    report.update({"cases": results, "guard_blocked": guard.blocked, "forbidden_modules_executed": bad_mods,
                   "forbidden_functions_executed": bad_funcs,
                   "forbidden_modules_loaded": [m for m in loaded if is_forbidden_module(m)],
                   "modules_executed": len(mods), "functions_executed": len(executed)})
    report["runtime_ok"] = not (guard.blocked or bad_mods or bad_funcs or report["forbidden_modules_loaded"])
    report["pass"] = report["static_ok"] and report["runtime_ok"]
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("static_ok", "runtime_ok", "pass", "guard_blocked",
                                              "forbidden_modules_executed", "forbidden_functions_executed")}))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
