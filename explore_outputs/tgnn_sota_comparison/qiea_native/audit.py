"""Fresh-model replay and source/selection audit of the migration pilot."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from common import HERE, SOURCE, inputs, load, sha256, verify_copy, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    base = Path(args.run).resolve()
    plan_path = base / "plan.json"
    plan = json.loads(plan_path.read_text())
    torch.set_num_threads(1)
    torch.manual_seed(0)
    verify_copy()
    _, events, model, _, checkpoint = load()
    assert sha256(checkpoint) == plan["checkpoint_sha256"]
    assert sha256(base / "targets.json") == plan["targets_sha256"]
    methods = {"qiea": "QIEA-TGX (native CF)", "greedy": "GreeDy (native)",
               "random_serialization_fix": "Random search (native, 500 draws)",
               "cody": "CoDy (official search + QIEA/cap adapter)", "ours": "Ours (QIEA-native port)"}
    summaries, all_errors, results = {}, [], {}
    artifact_hashes = {}
    with torch.no_grad():
        for method, label in methods.items():
            folder = base / method
            record = json.loads((folder / "manifest.json").read_text())
            assert record["status"] == "COMPLETE" and len(record["results"]) == 10
            assert record["plan_sha256"] == sha256(plan_path)
            assert record["checkpoint_sha256"] == plan["checkpoint_sha256"]
            if method != "cody":
                assert record["runner_sha256"] == sha256(HERE / "run.py")
                assert record["bootstrap_sha256"] in {
                    sha256(HERE / "common.py"), sha256(HERE / "common.before_json_fix.py")}
            else:
                assert record["bridge_sha256"] == sha256(HERE / "cody_bridge.py")
                for path, digest in record["official_core_hashes"].items():
                    assert sha256(HERE.parent / "sources/CoDy" / path) == digest
            fidelities, sizes = [], []
            for row, case in zip(record["results"], plan["cases"]):
                j = case["row_index"]
                assert row["event_id"] == int(case["target"][3]) and row["row_index"] == j
                assert row == json.loads((folder / f"result_{j:02d}.json").read_text())
                deleted = set(row["deleted"])
                assert len(deleted) == len(row["deleted"]) == row["deletion_count"]
                assert deleted.issubset(set(case["candidates"]))
                # For these ten specific N values, native round and floor caps coincide.
                assert row["native_budget"] == case["qiea_budget"]
                assert len(deleted) <= case["qiea_budget"]
                full = float(model.get_prob(*inputs(case["target"]))[0])
                replay = float(model.get_prob(*inputs(case["target"]),
                               edge_idx_preserve_list=sorted(set(case["candidates"])-deleted))[0])
                error = max(abs(full-row["p_full"]), abs(replay-row["p_deleted"]), abs(full-case["p_full"]))
                assert error < 1e-6
                assert abs(row["fidelity_pp"]-100*(full-replay)) < 1e-4
                if method == "ours":
                    assert record["ours_sha256"] == sha256(HERE / "ours.py")
                    selection = json.loads((folder / f"selection_{j:02d}.json").read_text())
                    assert set(selection["deleted"]) == deleted
                    assert selection["audit"]["baseline_identity_error"] < 1e-5
                    assert selection["audit"]["singleton_identity_max_error"] < 1e-5
                    assert selection["audit"]["native_full_calls_for_selection"] == len(case["candidates"])+1
                fidelities.append(100*(full-replay))
                sizes.append(len(deleted))
                all_errors.append(error)
            results[method] = np.asarray(fidelities)
            assert abs(float(np.mean(fidelities))-record["mean_fidelity_pp"]) < 1e-4
            summaries[method] = {"label": label, "mean_fidelity_pp": float(np.mean(fidelities)),
                                 "mean_deleted_events": float(np.mean(sizes)), "completed": 10}
            for p in folder.glob("*.json"):
                artifact_hashes[str(p.relative_to(base))] = sha256(p)

        # Check the CoDy connector with the cap made inactive: the official
        # search + native TemporalSelectionPolicy must give the same trajectory.
        from cody_bridge import QIEAWrapper, CandidateProvider, BoundedCoDy
        from cody.explainer.cody import CoDy
        case = dict(plan["cases"][0])
        case["qiea_budget"] = len(case["candidates"])
        wrapper1, wrapper2 = QIEAWrapper(model, events, case), QIEAWrapper(model, events, case)
        native = CoDy(wrapper1, candidates_size=len(case["candidates"]), selection_policy="temporal",
                      max_steps=200, approximate_predictions=False)
        native.subgraph_generator = CandidateProvider(wrapper1)
        plain = native.explain(int(case["target"][3]))
        bounded = BoundedCoDy(wrapper2).explain(int(case["target"][3]))
        assert np.array_equal(plain.event_ids, bounded.event_ids)
        assert plain.counterfactual_prediction == bounded.counterfactual_prediction
        assert wrapper1.evaluations == wrapper2.evaluations

    forbidden_imports = [m.__file__ for m in list(sys.modules.values())
                         if isinstance(getattr(m, "__file__", None), str)
                         and "/projects/LLM_Counterfactual_for_gnn/" in m.__file__]
    assert not forbidden_imports, forbidden_imports
    paired = {}
    for method in methods:
        if method == "ours":
            continue
        delta = results["ours"]-results[method]
        paired[method] = {"mean_ours_minus_baseline_pp": float(delta.mean()),
                          "wins": int(np.sum(delta > 1e-4)), "ties": int(np.sum(np.abs(delta) <= 1e-4)),
                          "losses": int(np.sum(delta < -1e-4))}
    write_json(base / "audit.json", {"status": "PASS", "fresh_model_replayed_explanations": 50,
                                     "max_prediction_error": max(all_errors),
                                     "cody_inactive_cap_matches_official_search": True,
                                     "old_project_runtime_imports": forbidden_imports,
                                     "all_method_caps_match_on_these_targets": True,
                                     "summaries": summaries, "paired": paired, "artifact_hashes": artifact_hashes})
    lines = ["# QIEA native deletion pilot: ten targets", "",
             "Migration succeeded; Ours has not beaten native QIEA-TGX or GreeDy on this pilot.", "",
             "Wikipedia / released native TGAT / factual=0 / existed=1 / sparse_ratio=0.1.",
             "Fidelity = 100*(p_full-p_deleted), in percentage points; larger is better. No clipping.", "",
             "| Method | Fidelity (pp) ↑ |", "|---|---:|"]
    for s in summaries.values():
        lines.append(f"| {s['label']} | {s['mean_fidelity_pp']:.2f} |")
    lines += ["| TGNNSHAP(Event) | Not run on this host |", "",
              "These are ten fixed published CF-existing targets, not a new temporal heldout sample or a full paper table.",
              "All methods use the same model, candidate pools, native deletion semantics and per-target maximum count.",
              "Actual deletion counts differ: " + "; ".join(f"{s['label']}: {s['mean_deleted_events']:.1f}" for s in summaries.values()) + ".", "",
              "QIEA, GreeDy and Random call unchanged native search functions. Random is best-of-500, not one random draw.",
              "CoDy retains official tree search with a QIEA model/candidate connector and an explicitly capped temporal policy;",
              "it is not a reproduction of CoDy's original backbone/candidate protocol. It favors small flipping sets.",
              "TGNNSHAP's native feature/timing imputation connector is outstanding; a generic KernelSHAP substitute is not reported as TGNNSHAP.", "",
              f"Fresh-model replay passed for all 50 saved explanations, max probability error {max(all_errors):.3g}.",
              "CoDy's capped connector, with cap inactive, matched the official temporal-search trajectory on the first fixed target.",
              "Ours passed empty/singleton reconstruction checks on every target and saved joint selections before scoring.",
              "Copied code/data hashes and absence of old-project runtime imports were verified.", "",
              "Failures retained: initial missing-import setup; Random's first attempt failed only while serializing a NumPy scalar.",
              "Random was rerun with the same seed/config after a JSON-only fix. Source searches and scores were not changed.",
              "Do not tune this ten-target set to claim a blind win; any new Ours variant needs separate validation.", "",
              "See audit.json, plan.json, per-method result files, and ../../qiea_native/PROTOCOL.md."]
    (base / "REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"audit": "PASS", "summaries": summaries, "paired": paired}, indent=2))


if __name__ == "__main__":
    main()
