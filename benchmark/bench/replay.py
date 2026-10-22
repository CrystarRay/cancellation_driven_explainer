"""Independent native replay: fidelity of saved explanations with a freshly
loaded model in a fresh process. The replayed fidelity is the reported metric."""
import contextlib
import io

import numpy as np
import torch

from . import baselines, host, paths


def replay_records(setting, kind, records, plan_cases):
    """records: dicts with case_id + kept; plan_cases: case_id -> plan case."""
    dataset, backbone = paths.SETTINGS[setting]
    torch.set_num_threads(1)
    cfg, events, model = host.load_model(dataset, backbone)   # fresh load, no cache
    out = []
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        for r in records:
            case = plan_cases[r["case_id"]]
            cands = set(case["candidates"])
            kept = sorted(map(int, r["kept"]))
            assert set(kept).issubset(cands)
            factual, existed = paths.TYPES[kind]
            size = len(kept) if factual else len(cands) - len(kept)
            p_full = float(model.get_prob(*host.inputs(case["target"]), edge_idx_preserve_list=sorted(cands))[0])
            p_expl = float(model.get_prob(*host.inputs(case["target"]), edge_idx_preserve_list=kept)[0])
            fid = baselines.fidelity_of(kind, p_full, p_expl)
            out.append({"method": r["method"], "case_id": r["case_id"], "phi": r["phi"],
                        "size": size, "floor_cap": case["floor_caps"][str(float(r["phi"]))],
                        "round_cap": case["round_caps"][str(float(r["phi"]))],
                        "p_full": p_full, "p_full_plan_error": abs(p_full - case["p_full"]),
                        "p_explanation": p_expl, "fidelity": fid,
                        "claimed_fidelity": r.get("native_fidelity"),
                        "claim_error": (abs(fid - r["native_fidelity"]) if r.get("native_fidelity") is not None else None),
                        "full_forward_calls": r.get("full_forward_calls"), "partial_calls": r.get("partial_calls", 0),
                        "surrogate_calls": r.get("surrogate_calls", 0), "seconds": r.get("seconds")})
    return out
