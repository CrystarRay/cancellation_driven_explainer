"""Held-out win-criterion table for the locked method (replayed fidelities only; no model calls).

Usage: final_report.py RUN_DIR [--split heldout] [--ours cgs_final] [--wc qiea_plus_wc] [--out-json FILE] [--out-md FILE]
Criterion (PROTOCOL.md, final addendum): per (setting, kind, phi) cell
 1. ours mean > every baseline mean (full-coverage natives, GreeDy/PGExplainer floor variants, T-GNNExplainer best on
    its subset, wall-clock-matched QIEA-TGX+);
 2. paired query bootstrap 95% CI (10k, seed 0) of ours - best baseline excludes 0 (and vs qiea_plus_wc);
 3. ours > primary ablation (cgs_final_additive) with paired CI excluding 0.
"""
import argparse, collections, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from bench import stats  # noqa: E402

FULL = ["qiea_native", "qiea", "qiea_plus", "ga", "greedy_floor", "random", "pg_floor", "cody"]
ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--split", default="heldout")
ap.add_argument("--ours", default="cgs_final"); ap.add_argument("--wc", default="qiea_plus_wc")
ap.add_argument("--out-json"); ap.add_argument("--out-md")
a = ap.parse_args()
OURS, WC = a.ours, a.wc
ABL, ABL2 = OURS + "_additive", OURS + "_additive_ctx"
data = collections.defaultdict(lambda: collections.defaultdict(dict))
fwd = collections.defaultdict(lambda: collections.defaultdict(dict))
for p in sorted((pathlib.Path(a.run) / "replay").glob("*.jsonl")):
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r["split"] == a.split:
                key = (r["setting"], r["kind"], r["phi"])
                data[key][r["variant"]][r["case_id"]] = r["fidelity"]
                fwd[key][r["variant"]][r["case_id"]] = (r.get("full_forward_calls"), r.get("seconds"))

def cmp(o, b, ids):
    s = stats.paired(np.array([o[i] for i in ids]), np.array([b[i] for i in ids]))
    return {"d": s["mean_diff"], "ci": list(s["ci95"]), "wtl": [s["win"], s["tie"], s["loss"]]}

rows = []
for key in sorted(data):
    by = data[key]
    if OURS not in by:
        continue
    ids = sorted(by[OURS])
    present = [b for b in FULL if b in by]
    common = sorted(set(ids).intersection(*[set(by[b]) for b in present])) if present else ids
    o = by[OURS]
    means = {b: float(np.mean([by[b][i] for i in common])) for b in present}
    best = max(means, key=means.get) if means else None
    row = {"setting": key[0], "kind": key[1], "phi": key[2], "n": len(common), "dropped": len(ids) - len(common),
           "ours_mean": float(np.mean([o[i] for i in common])), "ours_std": float(np.std([o[i] for i in common], ddof=1)),
           "baseline_means": means, "best": best}
    row["vs_best"] = cmp(o, by[best], common) if best else None
    if WC in by:
        wid = sorted(set(common) & set(by[WC])); row["wc_mean"] = float(np.mean([by[WC][i] for i in wid]))
        row["wc_ours_mean"] = float(np.mean([o[i] for i in wid]))          # same cases as the comparator
        row["vs_wc"] = cmp(o, by[WC], wid); row["n_wc"] = len(wid)
    if "tgnnex_best" in by:
        tid = sorted(set(common) & set(by["tgnnex_best"]))
        if tid:
            row["tgnnex_best"] = {"n": len(tid), "mean": float(np.mean([by["tgnnex_best"][i] for i in tid])),
                                  "ours_mean": float(np.mean([o[i] for i in tid])), **cmp(o, by["tgnnex_best"], tid)}
    for ab, nm in [(ABL, "vs_ablation"), (ABL2, "vs_ablation_ctx")]:
        if ab in by:
            aid = sorted(set(common) & set(by[ab])); row[nm] = cmp(o, by[ab], aid)
            row[nm]["abl_mean"] = float(np.mean([by[ab][i] for i in aid]))
    # truncated variants with full coverage of the common cases only (T-GNNExplainer's subset excluded)
    t5 = {b: float(np.mean([by[b][i] for i in common])) for b in by
          if b.endswith("_t500") and set(common) <= set(by[b])}
    row["t500_means"] = t5
    if t5:
        bt = max(t5, key=t5.get); tid = sorted(set(common) & set(by[bt])); row["vs_best_t500"] = {"best": bt, **cmp(o, by[bt], tid)}
    of = [fwd[key][OURS][i] for i in common]
    row["ours_max_forwards"] = max((x[0] or 0) for x in of); row["ours_mean_seconds"] = float(np.mean([x[1] or 0 for x in of]))
    c1 = best is not None and row["ours_mean"] > max(means.values()) and (WC not in by or row["wc_ours_mean"] > row["wc_mean"])
    if "tgnnex_best" in row:
        c1 = c1 and row["tgnnex_best"]["ours_mean"] > row["tgnnex_best"]["mean"]
    c2 = best is not None and row["vs_best"]["ci"][0] > 0 and (WC not in by or row["vs_wc"]["ci"][0] > 0)
    c3 = "vs_ablation" in row and row["vs_ablation"]["ci"][0] > 0
    row["criterion"] = {"mean_highest": bool(c1), "ci_excludes_0": bool(c2), "beats_ablation": bool(c3), "win": bool(c1 and c2 and c3)}
    rows.append(row)

lines = ["| setting | type | phi | n | ours (mean +- sd) | best baseline | d vs best [95% CI] | W/T/L | vs QIEA-TGX+ wall-clock [CI] | vs ablation [CI] | win |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    vb, vw, va = r["vs_best"], r.get("vs_wc"), r.get("vs_ablation")
    lines.append(f"| {r['setting']} | {r['kind']} | {r['phi']} | {r['n']} | {r['ours_mean']:.4f} +- {r['ours_std']:.4f} | "
                 f"{r['best']} {r['baseline_means'][r['best']]:.4f} | {vb['d']:+.4f} [{vb['ci'][0]:+.4f}, {vb['ci'][1]:+.4f}] | "
                 f"{'/'.join(map(str, vb['wtl']))} | " + (f"{vw['d']:+.4f} [{vw['ci'][0]:+.4f}, {vw['ci'][1]:+.4f}]" if vw else "-") +
                 " | " + (f"{va['d']:+.4f} [{va['ci'][0]:+.4f}, {va['ci'][1]:+.4f}]" if va else "-") +
                 f" | {'WIN' if r['criterion']['win'] else 'no'} |")
md = "\n".join(lines)
print(md)
main = [r for r in rows if r["phi"] == 0.2]
print(f"\nphi=0.2 wins: {sum(r['criterion']['win'] for r in main)}/{len(main)}")
if a.out_json:
    pathlib.Path(a.out_json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
if a.out_md:
    pathlib.Path(a.out_md).write_text(md + "\n", encoding="utf-8")
