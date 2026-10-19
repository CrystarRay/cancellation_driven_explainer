"""Unchanged native QIEA/GreeDy on validation, with original hop-row indices."""
import contextlib
import io
import json
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qiea_native"))
from common import SOURCE, inputs, load, native_module, sha256, verify_copy, write_json
from experiment import verify_lock


def main():
    root = Path(sys.argv[1]).resolve()
    verify_lock(root)
    plan_file = root / "validation_plan.json"
    plan = json.loads(plan_file.read_text())
    out = root / "validation_native_baselines"
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    random.seed(0)
    verify_copy()
    cfg, events, model, explainer, checkpoint = load()
    assert sha256(checkpoint) == plan["checkpoint_sha256"]
    table = np.loadtxt(SOURCE / "dataset/test_data/test_existed_cf_tgat_wikipedia.csv", delimiter=",")
    manifest = {"status": "RUNNING", "plan_sha256": sha256(plan_file), "results": []}
    write_json(out / "manifest.json", manifest)
    try:
        for method, filename in (("qiea", "QIEA-TGX_run.py"), ("greedy", "GreeDy_run.py")):
            module = native_module(filename)
            np.random.seed(0)
            with torch.no_grad():
                for case in plan["cases"]:
                    j, original_index = case["row_index"], case["source_row_index"]
                    assert np.array_equal(table[original_index], case["target"])
                    candidates, calls = set(case["candidates"]), []
                    original_get = model.get_prob

                    def observe(*a, **kw):
                        y = original_get(*a, **kw)
                        keep = kw.get("edge_idx_preserve_list")
                        if isinstance(keep, (list, np.ndarray)) and not kw.get("logit", False):
                            keep = set(map(int, keep))
                            if keep.issubset(candidates):
                                calls.append({"deleted": sorted(candidates-keep), "probability": float(y[0])})
                        return y

                    model.get_prob = observe
                    captured = io.StringIO()
                    try:
                        with contextlib.redirect_stdout(captured):
                            if method == "qiea":
                                result, n, p0, loops, _ = module.EA(
                                    explainer, model, 0, 0, table, events.copy(), original_index, 1,
                                    cfg, 0, 0, [1, 500], cfg.func_index)
                                size, fidelity = int(result[2]), float(result[1])
                                cap = case["qiea_budget"]
                            else:
                                result, n, p0, _, loops, _ = module.greedy_run(
                                    events, model, table, original_index, time.time(), 0, 1,
                                    cfg.sparse_ratio, cfg, explainer)
                                size, fidelity = int(result[-1][2]), float(result[-1][1])
                                cap = case["native_greedy_budget"]
                    finally:
                        model.get_prob = original_get
                        (out / f"{method}_{j:02d}.log").write_text(captured.getvalue())
                    assert n == len(candidates) and set(explainer.candidate_events) == candidates
                    assert abs(float(p0)-case["p_full"]) < 1e-6
                    matches = [r for r in calls if len(r["deleted"]) == size and
                               abs(r["probability"]-(float(p0)-fidelity)) < 1e-6]
                    assert matches and size <= cap
                    chosen = matches[0]
                    row = {"method": method, "row_index": j, "source_row_index": original_index,
                           "event_id": int(case["target"][3]), "deleted": chosen["deleted"],
                           "p_deleted": chosen["probability"], "fidelity_pp": 100*fidelity,
                           "native_cap": cap, "matches_common_cap": cap == case["qiea_budget"],
                           "model_calls_recorded": len(calls)}
                    write_json(out / f"{method}_{j:02d}.json", {"result": row, "native_result": result,
                               "native_loops": loops, "evaluations": calls})
                    manifest["results"].append(row)
                    write_json(out / "manifest.json", manifest)
                    print(json.dumps({"baseline": method, "completed": j+1}), flush=True)
        manifest["status"] = "COMPLETE"
    except BaseException:
        manifest["status"] = "FAILED"
        (out / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
