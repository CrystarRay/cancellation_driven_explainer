"""Paired selection-only experiment using the unchanged mechanism scorer."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qiea_native"))
from common import inputs, load, sha256, verify_copy, write_json
from ours import JointResponse
from search import Scores, combination


def verify_lock(root):
    locked = json.loads((root / "lock.json").read_text())
    for path, digest in locked["source_and_plan_hashes"].items():
        assert sha256(path) == digest, path
    return locked


@torch.no_grad()
def select(model, case, limit):
    started = time.monotonic()
    response = JointResponse(model, case)
    n = len(response.events)
    response.base = response.lower(())
    f0 = response.native(())
    singleton_logits, deltas = [], []
    for event in response.events:
        singleton_logits.append(response.native([event]))
        deltas.append(response.lower([event])-response.base)
    response.deltas = torch.stack(deltas)
    singletons = np.asarray(singleton_logits)
    g0 = float(response.predict(np.zeros((1, n), dtype=bool))[0])
    gs = response.predict(np.eye(n, dtype=bool))
    identity = max(abs(g0-f0), float(np.max(np.abs(gs-singletons))))
    assert identity < 1e-5, identity
    correction = (singletons-f0)-(gs-g0)
    sign = 1 if f0 > 0 else -1

    def mechanism(masks):
        logits = response.predict(masks)+(f0-g0)+masks @ correction
        return sign*(f0-logits)

    # Control uses the exact same native singletons, with no interaction term.
    additive = lambda masks: masks @ (sign*(f0-singletons))
    mechanism_scores = Scores(n, mechanism, ceiling=limit)
    selected, search_audit = combination(mechanism_scores, case["qiea_budget"], width=4)
    old = tuple(search_audit["old_greedy"])
    additive_scores = Scores(n, additive, ceiling=limit)
    additive_selected, additive_audit = combination(additive_scores, case["qiea_budget"], width=4)
    methods = {}
    for name, ids, scores in (("mechanism_greedy", old, mechanism_scores),
                             ("mechanism_combination", selected, mechanism_scores),
                             ("additive_combination", additive_selected, additive_scores)):
        methods[name] = {"deleted": response.events[list(ids)].tolist(),
                         "predicted_logit": float(f0-sign*scores.values[ids]),
                         "predicted_directional_effect": scores.values[ids]}
    # Save full surrogate landscape searched, including alternatives that might
    # explain wrong rankings. It contains no native joint outcomes.
    landscape = [{"deleted": response.events[list(ids)].tolist(), "predicted_logit": float(f0-sign*score)}
                 for ids, score in mechanism_scores.values.items()]
    return {"methods": methods, "mechanism_search": search_audit, "additive_search": additive_audit,
            "singleton_logits": singleton_logits, "original_logit": f0,
            "identity_max_error": identity, "native_full_calls": response.native_full_calls,
            "native_first_layer_batch_calls": response.partial_calls,
            "first_layer_context_count": len(response.contexts),
            "surrogate_top_layer_instances": response.surrogate_calls,
            "selection_seconds": time.monotonic()-started}, landscape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--cohort", choices=["development", "validation"], required=True)
    args = parser.parse_args()
    root = Path(args.run).resolve()
    locked = verify_lock(root)
    plan_path = root / f"{args.cohort}_plan.json"
    plan = json.loads(plan_path.read_text())
    out = root / args.cohort
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    verify_copy()
    _, _, model, _, checkpoint = load()
    assert sha256(checkpoint) == plan["checkpoint_sha256"]
    manifest = {"status": "RUNNING", "cohort": args.cohort, "plan_sha256": sha256(plan_path),
                "lock_sha256": sha256(root / "lock.json"), "results": []}
    write_json(out / "manifest.json", manifest)
    try:
        for case in plan["cases"]:
            j = case["row_index"]
            selection, landscape = select(model, case, locked["surrogate_score_ceiling"])
            assert selection["native_full_calls"] == len(case["candidates"])+1
            if args.cohort == "development":
                old = json.loads((Path(locked["current_research"]) / f"ours/result_{j:02d}.json").read_text())
                assert set(old["deleted"]) == set(selection["methods"]["mechanism_greedy"]["deleted"]), "anchor selection changed"
            # All methods' decisions are sealed before any native joint score.
            selection_file = out / f"selection_{j:02d}.json"
            write_json(selection_file, selection)
            write_json(out / f"landscape_{j:02d}.json", landscape)
            row = {"row_index": j, "event_id": int(case["target"][3]), "methods": {},
                   "selection_sha256": sha256(selection_file)}
            with torch.no_grad():
                for name, chosen in selection["methods"].items():
                    deleted = chosen["deleted"]
                    assert len(set(deleted)) == len(deleted) <= case["qiea_budget"]
                    remaining = sorted(set(case["candidates"])-set(deleted))
                    value = float(model.get_prob(*inputs(case["target"]), edge_idx_preserve_list=remaining)[0])
                    row["methods"][name] = {"deleted": deleted, "p_deleted": value,
                                             "fidelity_pp": 100*(case["p_full"]-value)}
            write_json(out / f"result_{j:02d}.json", row)
            manifest["results"].append(row)
            write_json(out / "manifest.json", manifest)
            print(json.dumps({"cohort": args.cohort, "completed": j+1,
                              "scored": selection["mechanism_search"]["unique_scored"],
                              "seconds": selection["selection_seconds"]}), flush=True)
        manifest["status"] = "COMPLETE"
    except BaseException:
        manifest["status"] = "FAILED"
        (out / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
