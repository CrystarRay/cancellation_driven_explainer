"""Wave 6S lock-rule evaluation of a standalone candidate (replayed fidelities only; no model calls).

Usage: standalone_eval.py --cand-run DIR --ours NAME [--v2-run DIR] [--wc-rerun DIR] [--ref cgs_w5final] [--out-json FILE]
Spent v2 (split heldout2), per (setting, kind, phi) cell:
 - best baseline = highest mean among full-coverage natives / floor variants on the shared cases (as final_report.py);
   T-GNNExplainer (best of its runs) on its subset;
 - wall-clock-matched QIEA-TGX+ from the v2 run, TGN-Wiki CF/existing phi=0.2 replaced by the re-run (2d7ec644);
   its budgets are CGS-W5's search times (caveat in HYPOTHESES.md, Wave 6S);
 - the CGS-W5 reference (QIEA-based, run 1efd2a62).
Lock conditions (HYPOTHESES.md, Wave 6S + Amendment 2): (1) CI > 0 vs best in all 12 CF comparisons; (2) dev mean of
per-cell differences vs NAME_additive > 0; (3) no CF cell worse than the reference by more than 0.002.
Amendment 3 (speed): per-cell mean search_seconds of NAME vs the reference (explain records); (5) CI > 0 vs the
own-time wall-clock-matched QIEA-TGX+ (--wc-own, budgeted by NAME's own per-case search_seconds, in the candidate
run) in every CF comparison where NAME is slower than the reference, and in every Reddit CF comparison.
"""
import argparse, collections, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from bench import stats  # noqa: E402

RUNS = pathlib.Path(r"C:\Users\vuong\.local\share\openresearch\local-runs")
FULL = ["qiea_native", "qiea", "qiea_plus", "ga", "greedy_floor", "random", "pg_floor", "cody"]
ap = argparse.ArgumentParser()
ap.add_argument("--cand-run", required=True); ap.add_argument("--ours", required=True)
ap.add_argument("--v2-run", default=str(RUNS / "1efd2a62-d8d9-44dd-b59d-6bf7ad9583db" / "repo" / "bench_out"))
ap.add_argument("--wc-rerun", default=str(RUNS / "2d7ec644-6701-4091-8fd5-7f5520d9538b" / "repo" / "bench_out"))
ap.add_argument("--ref", default="cgs_w5final"); ap.add_argument("--out-json")
ap.add_argument("--wc-own", default="qiea_plus_wc_own")
a = ap.parse_args()


def load(d, split):
    fid = collections.defaultdict(lambda: collections.defaultdict(dict))
    meta = collections.defaultdict(lambda: collections.defaultdict(dict))
    for p in sorted((pathlib.Path(d) / "replay").glob("*.jsonl")):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["split"] == split:
                    k = (r["setting"], r["kind"], r["phi"])
                    fid[k][r["variant"]][r["case_id"]] = r["fidelity"]
                    meta[k][r["variant"]][r["case_id"]] = (r.get("full_forward_calls") or 0, r.get("seconds") or 0.0)
    return fid, meta


def cmp(o, b, ids):
    s = stats.paired(np.array([o[i] for i in ids]), np.array([b[i] for i in ids]))
    return {"d": s["mean_diff"], "ci": [float(x) for x in s["ci95"]], "wtl": [s["win"], s["tie"], s["loss"]]}


def search_sec(run, var):
    out = collections.defaultdict(dict)
    for p in (pathlib.Path(run) / "runs" / var).glob("*/shard*_heldout2.jsonl"):
        setting, kind, phi = p.parent.name.split("__")
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                out[(setting, kind, float(phi[3:]))][r["case_id"]] = float(r.get("search_seconds") or r["seconds"])
    return out


base, bmeta = load(a.v2_run, "heldout2")
ss_ours, ss_ref = search_sec(a.cand_run, a.ours), search_sec(a.v2_run, a.ref)
rerun, _ = load(a.wc_rerun, "heldout2")
for k, by in rerun.items():
    if "qiea_plus_wc" in by:
        base[k]["qiea_plus_wc"] = by["qiea_plus_wc"]
cand, cmeta = load(a.cand_run, "heldout2")
rows = []
for k in sorted(cand):
    if a.ours not in cand[k]:
        continue
    o, by = cand[k][a.ours], base[k]
    present = [b for b in FULL if b in by]
    ids = sorted(set(o).intersection(*[set(by[b]) for b in present]))
    means = {b: float(np.mean([by[b][i] for i in ids])) for b in present}
    best = max(means, key=means.get)
    row = {"setting": k[0], "kind": k[1], "phi": k[2], "n": len(ids), "dropped": len(o) - len(ids),
           "ours_mean": float(np.mean([o[i] for i in ids])), "ours_std": float(np.std([o[i] for i in ids], ddof=1)),
           "best": best, "best_mean": means[best], "vs_best": cmp(o, by[best], ids)}
    if "qiea_plus_wc" in by:
        w = sorted(set(ids) & set(by["qiea_plus_wc"]))
        row["wc_mean"] = float(np.mean([by["qiea_plus_wc"][i] for i in w])); row["vs_wc"] = cmp(o, by["qiea_plus_wc"], w)
    if "tgnnex_best" in by:
        t = sorted(set(ids) & set(by["tgnnex_best"]))
        row["tgnnex"] = {"n": len(t), "mean": float(np.mean([by["tgnnex_best"][i] for i in t])),
                         "ours": float(np.mean([o[i] for i in t]))}
    if a.ref in by:
        r_ids = sorted(set(ids) & set(by[a.ref]))
        row["ref_mean"] = float(np.mean([by[a.ref][i] for i in r_ids])); row["vs_ref"] = cmp(o, by[a.ref], r_ids)
        row["ref_sec"] = float(np.mean([bmeta[k][a.ref][i][1] for i in r_ids]))
    row["ours_sec"] = float(np.mean([cmeta[k][a.ours][i][1] for i in ids]))
    if ss_ours.get(k) and ss_ref.get(k):
        sid = sorted(set(ss_ours[k]) & set(ss_ref[k]))
        row["ours_search_sec"] = float(np.mean([ss_ours[k][i] for i in sid]))
        row["ref_search_sec"] = float(np.mean([ss_ref[k][i] for i in sid]))
    if a.wc_own in cand[k]:
        w = sorted(set(ids) & set(cand[k][a.wc_own]))
        row["wc_own_mean"] = float(np.mean([cand[k][a.wc_own][i] for i in w])); row["vs_wc_own"] = cmp(o, cand[k][a.wc_own], w)
        row["n_wc_own"] = len(w)
    row["ours_max_fwd"] = int(max(cmeta[k][a.ours][i][0] for i in ids))
    rows.append(row)

print(f"== {a.ours} on spent v2 (heldout2), CF first")
hdr = (f"{'setting':11s} {'kind':14s} phi  n   ours (mean+-sd)    best baseline        d vs best [CI]               "
       f"W/T/L     vs QIEA+wc [CI]              vs {a.ref} [CI]           sec ours/ref  fwd")
print(hdr)
cf = [r for r in rows if r["kind"].startswith("cf")]
fac = [r for r in rows if r["kind"].startswith("fac")]
for r in cf + fac:
    vb, vw, vr = r["vs_best"], r.get("vs_wc"), r.get("vs_ref")
    print(f"{r['setting']:11s} {r['kind']:14s} {r['phi']:.1f} {r['n']:3d} {r['ours_mean']:.4f}+-{r['ours_std']:.4f}  "
          f"{r['best']:12s} {r['best_mean']:.4f}  {vb['d']:+.4f} [{vb['ci'][0]:+.4f},{vb['ci'][1]:+.4f}]  "
          f"{'/'.join(map(str, vb['wtl'])):9s} "
          + (f"{vw['d']:+.4f} [{vw['ci'][0]:+.4f},{vw['ci'][1]:+.4f}]  " if vw else " " * 30)
          + (f"{vr['d']:+.4f} [{vr['ci'][0]:+.4f},{vr['ci'][1]:+.4f}]  " if vr else " " * 30)
          + f"{r['ours_sec']:5.1f}/{r.get('ref_sec', float('nan')):5.1f}  {r['ours_max_fwd']}"
          + (f"  tgnnex[{r['tgnnex']['n']}] {r['tgnnex']['mean']:.4f} vs {r['tgnnex']['ours']:.4f}" if "tgnnex" in r else ""))

# dev ablation
dev, _ = load(a.cand_run, "dev")
abl = a.ours + "_additive"
diffs, abl_rows = [], []
print(f"\n== dev: {a.ours} vs {abl}")
for k in sorted(dev):
    if a.ours in dev[k] and abl in dev[k]:
        ids = sorted(set(dev[k][a.ours]) & set(dev[k][abl]))
        c = cmp(dev[k][a.ours], dev[k][abl], ids)
        diffs.append(c["d"]); abl_rows.append({"setting": k[0], "kind": k[1], "phi": k[2], "n": len(ids), **c})
        print(f"{k[0]:11s} {k[1]:14s} phi={k[2]} n={len(ids):3d} d={c['d']:+.4f} [{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}] "
              f"W/T/L {'/'.join(map(str, c['wtl']))}")

c1 = [r for r in cf]
cond1 = len(c1) == 12 and all(r["vs_best"]["ci"][0] > 0 for r in c1)
cond2 = bool(diffs) and float(np.mean(diffs)) > 0
cond3 = all(r["vs_ref"]["d"] >= -0.002 for r in c1)
print("\n== Amendment 3: search time vs the reference, and the own-time QIEA-TGX+ comparator (CF)")
bind = []
for r in rows:
    slower = r.get("ours_search_sec", 0) > r.get("ref_search_sec", float("inf"))
    binding = r["kind"].startswith("cf") and (slower or r["setting"] in ("tgat_reddit", "tgn_reddit"))
    vw = r.get("vs_wc_own")
    if binding:
        bind.append(r)
    print(f"{r['setting']:11s} {r['kind']:14s} {r['phi']:.1f} search s ours {r.get('ours_search_sec', float('nan')):5.2f} "
          f"ref {r.get('ref_search_sec', float('nan')):5.2f} {'SLOWER' if slower else 'faster'}"
          + (f" | vs own-time QIEA+ wc (n={r['n_wc_own']}) {vw['d']:+.4f} [{vw['ci'][0]:+.4f},{vw['ci'][1]:+.4f}] "
             f"W/T/L {'/'.join(map(str, vw['wtl']))}" if vw else " | own-time wc: missing")
          + (" [binding]" if binding else ""))
cond5 = all(r.get("vs_wc_own") and r["vs_wc_own"]["ci"][0] > 0 for r in bind)
print(f"\nCF comparisons: {len(c1)}; CI>0 vs best: {sum(r['vs_best']['ci'][0] > 0 for r in c1)}/{len(c1)}; "
      f"vs QIEA+wc CI>0: {sum(r.get('vs_wc', {'ci': [0]})['ci'][0] > 0 for r in c1)}/{len(c1)}")
print(f"factual phi=0.2 CI>0 vs best: {sum(r['vs_best']['ci'][0] > 0 for r in fac)}/{len(fac)}")
print(f"cond1 (12 CF CI>0 vs best): {cond1}")
print(f"cond2 (dev mean per-cell d vs additive = {np.mean(diffs) if diffs else float('nan'):+.5f} over {len(diffs)} cells): {cond2}")
print(f"cond3 (no CF cell worse than {a.ref} by > 0.002; worst {min(r['vs_ref']['d'] for r in c1):+.4f}): {cond3}")
print(f"cond5 (Amendment 3: CI > 0 vs own-time QIEA-TGX+ in {len(bind)} binding CF comparisons): {cond5}")
if a.out_json:
    pathlib.Path(a.out_json).write_text(json.dumps({"rows": rows, "dev_ablation": abl_rows,
                                                    "cond": {"1": cond1, "2": cond2, "3": cond3, "5": cond5}}, indent=1),
                                        encoding="utf-8")
