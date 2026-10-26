"""CF fidelity from explain records (no model calls), for candidates whose run stopped before its replay task.

fid = sign * (sigmoid(sign * best_objective_logit) - sigmoid(sign * full_objective_logit)), sign = +1 for
cf_nonexisted and -1 for cf_existed (objective = sign * logit). This equals the replayed CF fidelity up to float
error; --check verifies it against a run's replayed fidelities.
Usage: record_fidelity.py --cand-run DIR --ours NAME [--check-run DIR --check-variant NAME] [--out-json FILE]
"""
import argparse, collections, json, math, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from bench import stats  # noqa: E402

RUNS = pathlib.Path(r"C:\Users\vuong\.local\share\openresearch\local-runs")
FULL = ["qiea_native", "qiea", "qiea_plus", "ga", "greedy_floor", "random", "pg_floor", "cody"]
ap = argparse.ArgumentParser()
ap.add_argument("--cand-run", required=True); ap.add_argument("--ours", required=True)
ap.add_argument("--v2-run", default=str(RUNS / "1efd2a62-d8d9-44dd-b59d-6bf7ad9583db" / "repo" / "bench_out"))
ap.add_argument("--check-run"); ap.add_argument("--check-variant"); ap.add_argument("--out-json")
a = ap.parse_args()
sig = lambda z: 1 / (1 + math.exp(-z))


def rec_fid(run, var):
    out = collections.defaultdict(dict)
    for p in (pathlib.Path(run) / "runs" / var).glob("*__cf_*/shard*_heldout2.jsonl"):
        setting, kind, phi = p.parent.name.split("__")
        s = -1.0 if kind == "cf_existed" else 1.0
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                out[(setting, kind, float(phi[3:]))][r["case_id"]] = s * (sig(s * r["best_objective_logit"]) - sig(s * r["full_objective_logit"]))
    return out


def replay(run):
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    for p in (pathlib.Path(run) / "replay").glob("*__cf_*.jsonl"):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["split"] == "heldout2":
                    out[(r["setting"], r["kind"], r["phi"])][r["variant"]][r["case_id"]] = r["fidelity"]
    return out


if a.check_run:
    rf, rp = rec_fid(a.check_run, a.check_variant), replay(a.check_run)
    err = [abs(v - rp[k][a.check_variant][i]) for k in rf for i, v in rf[k].items() if i in rp[k].get(a.check_variant, {})]
    print(f"check {a.check_variant}: max |record fid - replay fid| = {max(err):.2e} over {len(err)} cases")
cand, base = rec_fid(a.cand_run, a.ours), replay(a.v2_run)
rows = []
for k in sorted(cand):
    o, by = cand[k], base[k]
    ids = sorted(set(o).intersection(*[set(by[b]) for b in FULL if b in by]))
    means = {b: np.mean([by[b][i] for i in ids]) for b in FULL if b in by}
    best = max(means, key=means.get)
    sb = stats.paired(np.array([o[i] for i in ids]), np.array([by[best][i] for i in ids]))
    rid = [i for i in ids if i in by["cgs_w5final"]]
    sr = stats.paired(np.array([o[i] for i in rid]), np.array([by["cgs_w5final"][i] for i in rid]))
    row = {"cell": "__".join(map(str, k)), "n": len(ids), "ours": float(np.mean([o[i] for i in ids])), "best": best,
           "best_mean": float(means[best]), "d_best": sb["mean_diff"], "ci_best": list(sb["ci95"]),
           "d_w5": sr["mean_diff"], "ci_w5": list(sr["ci95"])}
    rows.append(row)
    print(f"{row['cell']:32s} n={len(ids):3d} ours {row['ours']:.4f} best {best} {row['best_mean']:.4f} "
          f"d {sb['mean_diff']:+.4f} [{sb['ci95'][0]:+.4f},{sb['ci95'][1]:+.4f}] | vs CGS-W5 {sr['mean_diff']:+.4f} "
          f"[{sr['ci95'][0]:+.4f},{sr['ci95'][1]:+.4f}]")
if a.out_json:
    pathlib.Path(a.out_json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
