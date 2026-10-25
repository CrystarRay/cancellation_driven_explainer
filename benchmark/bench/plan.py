"""Build frozen per-cell plans: candidate sets, hop tables, p_full and caps.

Split rule (fixed before any explanation search in this benchmark):
- held-out: native QIEA list rows; for cf_existed only rows 21-100 (index 20-99),
  because rows 1-20 were inspected by earlier project work;
- dev: cf_existed native rows 1-20, plus a seeded pool drawn with a replica of the
  native generator, disjoint from every native list target of the dataset.
"""
import contextlib
import hashlib
import io
import json

import numpy as np

from . import host, paths, targets

PHIS = (0.1, 0.2, 0.3, 0.4, 0.5)
DEV_SEED = 20261020


def floor_cap(n, phi):
    return max(1, int(phi * n))


def round_cap(n, phi):
    return max(1, int(round(n * phi)))


def case_record(model, cfg, events, base, setting, kind, target, case_id, split, source, row):
    dataset, backbone = paths.SETTINGS[setting]
    factual, existed = paths.TYPES[kind]
    ev, cands = host.candidates_for(model, cfg, events, base, target, existed)
    table, uniq = targets.compute_hops(ev, target, finder=model.ngh_finder)
    assert uniq == cands, (case_id, "hop-derived candidates differ")
    with contextlib.redirect_stdout(io.StringIO()):
        p_full = float(model.get_prob(*host.inputs(target), edge_idx_preserve_list=ev)[0])
        p_cand = float(model.get_prob(*host.inputs(target), edge_idx_preserve_list=cands)[0])
    correct = (p_full > 0.5) if existed else (p_full < 0.5)
    rec = {"case_id": case_id, "setting": setting, "kind": kind, "split": split, "source": source,
           "row": row, "target": [float(x) for x in target], "candidates": cands, "hops": table,
           "n_candidates": len(cands), "p_full": p_full, "candidate_identity_error": abs(p_full - p_cand),
           "correct_prediction": bool(correct),
           "floor_caps": {str(p): floor_cap(len(cands), p) for p in PHIS},
           "round_caps": {str(p): round_cap(len(cands), p) for p in PHIS}}
    if source == "native":
        native, name = targets.native_hops(dataset, backbone, kind, row)
        rec["native_hop_file"] = name
        rec["native_hops_identical"] = native == table
    return rec


def build_cell(setting, kind, dev_n, seed):
    dataset, backbone = paths.SETTINGS[setting]
    factual, existed = paths.TYPES[kind]
    cfg, events, model = host.load_model(dataset, backbone)
    base = host.make_explainer(model, cfg, events)
    lst, list_file = targets.native_list(dataset, backbone, kind)
    cases = []
    for row, target in enumerate(lst):
        split = "dev" if (kind == "cf_existed" and row < 20) else "heldout"
        cases.append(case_record(model, cfg, events, base, setting, kind, target,
                                 f"{setting}/{kind}/native/{row:03d}", split, "native", row))
    # Exclude every native target of this dataset (both backbones, all kinds).
    exclude = set()
    for b in ("tgat", "tgn"):
        for k in paths.TYPES:
            for t in targets.native_list(dataset, b, k)[0]:
                exclude.add((int(t[0]), int(t[1]), float(t[2]), int(t[3])))
    pool = targets.generate_pool(model, cfg, events, base, existed, dev_n, seed, exclude)
    for i, target in enumerate(pool):
        cases.append(case_record(model, cfg, events, base, setting, kind, target,
                                 f"{setting}/{kind}/devpool/{i:03d}", "dev", "devpool", i))
    return {"setting": setting, "dataset": dataset, "backbone": backbone, "kind": kind,
            "factual": factual, "existed": existed, "native_list": list_file.name,
            "native_list_sha256": host.sha256(list_file),
            "checkpoint_sha256": host.sha256(cfg.models.ckpt_path),
            "dev_seed": seed, "dev_pool_size": dev_n, "cases": cases}


HELDOUT2_SEED = 20261023


def build_heldout2(setting, kind, n, seed, plans_root=None):
    """Fresh, disclosed second held-out set (drawn after the first held-out set was spent):
    n targets from the seeded replica of the native generator (as the dev pools), excluding every
    native target of the dataset and every target already in any plan of the dataset."""
    dataset, backbone = paths.SETTINGS[setting]
    factual, existed = paths.TYPES[kind]
    cfg, events, model = host.load_model(dataset, backbone)
    base = host.make_explainer(model, cfg, events)
    exclude = set()
    for b in ("tgat", "tgn"):
        for k in paths.TYPES:
            for t in targets.native_list(dataset, b, k)[0]:
                exclude.add((int(t[0]), int(t[1]), float(t[2]), int(t[3])))
    for s2, (ds2, _) in paths.SETTINGS.items():
        if ds2 != dataset:
            continue
        for k in paths.TYPES:
            for c in load_plan(s2, k, plans_root)["cases"]:
                t = c["target"]
                exclude.add((int(t[0]), int(t[1]), float(t[2]), int(t[3])))
    pool = targets.generate_pool(model, cfg, events, base, existed, n, seed, exclude)
    cases = [case_record(model, cfg, events, base, setting, kind, target,
                         f"{setting}/{kind}/heldout2/{i:03d}", "heldout2", "heldout2", i)
             for i, target in enumerate(pool)]
    return {"setting": setting, "dataset": dataset, "backbone": backbone, "kind": kind,
            "factual": factual, "existed": existed, "checkpoint_sha256": host.sha256(cfg.models.ckpt_path),
            "heldout2_seed": seed, "heldout2_size": n, "n_excluded": len(exclude), "cases": cases}


HELDOUT3_SEED = 20261025


def build_heldout3(setting, kind, n, seed):
    """Fresh, disclosed third held-out set (drawn after held-out v2 was spent by the wave-5 final):
    n targets from the seeded replica of the native generator, excluding every native target of the
    dataset and every target already in any plan of the dataset (plans/: dev + v1; plans_h2/: v2)."""
    dataset, backbone = paths.SETTINGS[setting]
    factual, existed = paths.TYPES[kind]
    cfg, events, model = host.load_model(dataset, backbone)
    base = host.make_explainer(model, cfg, events)
    exclude = set()
    for b in ("tgat", "tgn"):
        for k in paths.TYPES:
            for t in targets.native_list(dataset, b, k)[0]:
                exclude.add((int(t[0]), int(t[1]), float(t[2]), int(t[3])))
    for root in (paths.PLANS, paths.BENCH / "plans_h2"):
        for s2, (ds2, _) in paths.SETTINGS.items():
            if ds2 != dataset:
                continue
            for k in paths.TYPES:
                for c in load_plan(s2, k, root)["cases"]:
                    t = c["target"]
                    exclude.add((int(t[0]), int(t[1]), float(t[2]), int(t[3])))
    pool = targets.generate_pool(model, cfg, events, base, existed, n, seed, exclude)
    cases = [case_record(model, cfg, events, base, setting, kind, target,
                         f"{setting}/{kind}/heldout3/{i:03d}", "heldout3", "heldout3", i)
             for i, target in enumerate(pool)]
    return {"setting": setting, "dataset": dataset, "backbone": backbone, "kind": kind,
            "factual": factual, "existed": existed, "checkpoint_sha256": host.sha256(cfg.models.ckpt_path),
            "heldout3_seed": seed, "heldout3_size": n, "n_excluded": len(exclude), "cases": cases}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def load_plan(setting, kind, root=None):
    return json.loads(((root or paths.PLANS) / f"{setting}__{kind}.json").read_text())
