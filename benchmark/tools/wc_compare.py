"""Dev comparison against the wall-clock-matched QIEA-TGX+ (conservative: per case the better of native QIEA-TGX+ and
its best set within our per-case search time), using replayed fidelities only.
Usage: wc_compare.py --baseline-run DIR --wc-run DIR --ours RUN#VARIANT[#kinds] [...] [--split dev]"""
import argparse, collections, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from bench import stats  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--baseline-run", required=True); ap.add_argument("--wc-run", required=True)
ap.add_argument("--ours", nargs="+", required=True)
ap.add_argument("--split", default="dev")
a = ap.parse_args()
def load(d):
    out = collections.defaultdict(dict)
    for p in (pathlib.Path(d) / "replay").glob("*.jsonl"):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["split"] == a.split:
                    out[(r["setting"], r["kind"], r["phi"], r["variant"])][r["case_id"]] = r["fidelity"]
    return out
base, wc = load(a.baseline_run), load(a.wc_run)
ours = {}
for spec in a.ours:
    run, var, *kinds = spec.split("#")
    for k, v in load(run).items():
        if k[3] == var and (not kinds or k[1] in kinds[0].split(",")):
            ours[k[:3]] = v
for key in sorted(ours):
    o = ours[key]; nat = base.get(key + ("qiea_plus",), {}); w = wc.get(key + ("qiea_plus_wc",), {})
    ids = sorted(set(o) & set(nat))
    cons = np.array([max(nat[i], w.get(i, -np.inf)) for i in ids])
    ov = np.array([o[i] for i in ids])
    s = stats.paired(ov, cons)
    print(f"{key[0]:11s} {key[1]:14s} phi={key[2]} n={len(ids):2d} ours {ov.mean():.4f} | QIEA+ native {np.mean([nat[i] for i in ids]):.4f} "
          f"wc(conservative) {cons.mean():.4f} (wc missing {sum(i not in w for i in ids)}) | d={s['mean_diff']:+.4f} "
          f"CI[{s['ci95'][0]:+.4f},{s['ci95'][1]:+.4f}] W/T/L {s['win']}/{s['tie']}/{s['loss']}")
