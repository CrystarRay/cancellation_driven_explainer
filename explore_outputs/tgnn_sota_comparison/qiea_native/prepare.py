"""Freeze ten native CF-existing targets before any explanation search."""
import argparse
import contextlib
import io
import json

import numpy as np
import torch

from common import HERE, SOURCE, inputs, load, sha256, verify_copy, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from pathlib import Path
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    copied = verify_copy()
    cfg, events, model, explainer, checkpoint = load()
    target_file = SOURCE / "dataset/test_data/test_existed_cf_tgat_wikipedia.csv"
    targets = np.loadtxt(target_file, delimiter=",")[:10]
    # Commit the row rule and raw targets before checking model predictions.
    write_json(out / "targets.json", {"selection": "first 10 rows, native cf_existed TGAT Wikipedia",
                                     "source_sha256": sha256(target_file), "targets": targets.tolist()})
    cases = []
    with torch.no_grad():
        for j, row in enumerate(targets):
            idx = int(row[3])
            record = events.iloc[idx-1]
            assert (int(record.u), int(record.i), float(record.ts)) == (int(row[0]), int(row[1]), float(row[2]))
            with contextlib.redirect_stdout(io.StringIO()):
                explainer._initialize(idx)
            candidates = list(map(int, explainer.candidate_events))
            p_full = float(model.get_prob(*inputs(row))[0])
            p_candidates = float(model.get_prob(*inputs(row), edge_idx_preserve_list=candidates)[0])
            p_native_dataframe = float(model.get_prob(*inputs(row), edge_idx_preserve_list=events)[0])
            assert p_full > 0.5, (j, "native target no longer correctly predicted", p_full)
            assert max(abs(p_full-p_candidates), abs(p_full-p_native_dataframe)) < 1e-6
            case = {"row_index": j, "target": row.tolist(), "candidates": candidates,
                    "p_full": p_full, "candidate_identity_error": abs(p_full-p_candidates),
                    "dataframe_identity_error": abs(p_full-p_native_dataframe),
                    "qiea_budget": max(1, int(float(cfg.sparse_ratio)*len(candidates)))}
            cases.append(case)
            print(json.dumps({"row": j, "event": idx, "candidates": len(candidates), "p_full": p_full}), flush=True)
    write_json(out / "plan.json", {
        "status": "FROZEN_BEFORE_SEARCH", "dataset": "wikipedia", "backbone": "native_tgat",
        "factual": 0, "existed": 1, "operation": "deletion_only", "seed": 0,
        "sparse_ratio": float(cfg.sparse_ratio), "n_trials": int(cfg.n_trials),
        "QIEA_agents": int(cfg.QIEA_agents), "func_index": int(cfg.func_index),
        "metric": "100*(p_full-p_deleted), percentage points, no clipping",
        "semantics": "native edge_idx_preserve_list: filter after recent-K, compact retained slots, no backfill",
        "checkpoint_sha256": sha256(checkpoint), "copy_manifest_sha256": sha256(HERE / "COPY_MANIFEST.json"),
        "copied_files_verified": copied, "targets_sha256": sha256(out / "targets.json"), "cases": cases})


if __name__ == "__main__":
    main()
