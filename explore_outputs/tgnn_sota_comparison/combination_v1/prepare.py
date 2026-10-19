"""Freeze disjoint validation targets and candidate inputs before selection."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FRAMEWORK = HERE.parent / "qiea_native"
sys.path.insert(0, str(FRAMEWORK))
from common import SOURCE, inputs, load, sha256, verify_copy, write_json

RUN = HERE.parent / "runs/qiea_combination_v1"
ANCHOR = HERE.parent / "runs/qiea_native_deletion_pilot10_v2"


def main():
    RUN.mkdir(exist_ok=False)
    source = SOURCE / "dataset/test_data/test_existed_cf_tgat_wikipedia.csv"
    table = np.loadtxt(source, delimiter=",")
    old_plan = json.loads((ANCHOR / "plan.json").read_text())
    validation = table[10:20]
    assert not (set(validation[:, 3]) & set(c["target"][3] for c in old_plan["cases"]))
    assert len(set(validation[:, 3])) == 10
    write_json(RUN / "validation_targets.json", {"source_sha256": sha256(source),
                "source_rows": list(range(10, 20)), "targets": validation.tolist()})
    torch.set_num_threads(1)
    torch.manual_seed(0)
    verify_copy()
    _, events, model, explainer, checkpoint = load()
    assert sha256(checkpoint) == old_plan["checkpoint_sha256"]
    dev_plan = json.loads(json.dumps(old_plan))
    dev_plan["cohort"] = "development_seen10"
    for j, case in enumerate(dev_plan["cases"]):
        case["source_row_index"] = j
    val_plan = {k: v for k, v in dev_plan.items() if k not in ("cases", "targets_sha256")}
    val_plan["cohort"] = "validation_disjoint10"
    val_plan["targets_sha256"] = sha256(RUN / "validation_targets.json")
    cases = []
    with torch.no_grad():
        for j, row in enumerate(validation):
            idx = int(row[3])
            record = events.iloc[idx-1]
            assert (int(record.u), int(record.i), float(record.ts)) == (int(row[0]), int(row[1]), float(row[2]))
            with contextlib.redirect_stdout(io.StringIO()):
                explainer._initialize(idx)
            candidates = list(map(int, explainer.candidate_events))
            full = float(model.get_prob(*inputs(row))[0])
            restricted = float(model.get_prob(*inputs(row), edge_idx_preserve_list=candidates)[0])
            assert full > 0.5 and abs(full-restricted) < 1e-6
            cap = max(1, int(0.1*len(candidates)))
            cases.append({"row_index": j, "source_row_index": j+10, "target": row.tolist(),
                          "candidates": candidates, "p_full": full, "qiea_budget": cap,
                          "native_greedy_budget": max(1, int(round(0.1*len(candidates)))),
                          "candidate_identity_error": abs(full-restricted)})
            print(json.dumps({"validation_row": j, "event": idx, "n": len(candidates), "cap": cap}), flush=True)
    val_plan["cases"] = cases
    write_json(RUN / "development_plan.json", dev_plan)
    write_json(RUN / "validation_plan.json", val_plan)
    files = [*HERE.glob("*.py"), HERE / "PROTOCOL.md", *FRAMEWORK.glob("*.py"),
             FRAMEWORK / "COPY_MANIFEST.json", FRAMEWORK / "DEPENDENCY_MANIFEST.json",
             ANCHOR / "plan.json", ANCHOR / "ours/manifest.json", source,
             RUN / "development_plan.json", RUN / "validation_plan.json", RUN / "validation_targets.json"]
    write_json(RUN / "lock.json", {"branch": subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip(),
               "git_head": subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               "current_research": str(ANCHOR), "checkpoint_sha256": sha256(checkpoint),
               "source_and_plan_hashes": {str(p.resolve()): sha256(p) for p in files},
               "beam_width": 4, "surrogate_score_ceiling": 50000, "swap_passes": 1,
               "no_native_joint_queries_during_selection": True})


if __name__ == "__main__":
    main()
