"""Dev-split tuning harness for standalone configurations (development data only; never held-out).

Runs configurations of bench.standalone on the first n dev cases of one cell and compares per-case objectives with
reference runs' records (e.g. CGS-W5 dev records, S1 dev records). For CF types the objective difference is converted
to a fidelity difference: fid = sign * sigmoid(sign * objective) + const per case.

Usage: dev_tune.py SETTING KIND N CONFIGS_JSON [--ref NAME=RUN_DIR#VARIANT ...] [--device cpu] [--start 0]
"""
import argparse, json, math, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch  # noqa: E402
from bench import paths, plan, standalone_adapter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("setting"); ap.add_argument("kind"); ap.add_argument("n", type=int); ap.add_argument("configs")
ap.add_argument("--ref", nargs="*", default=[]); ap.add_argument("--device", default="cpu")
ap.add_argument("--start", type=int, default=0); ap.add_argument("--phi", default="0.2")
a = ap.parse_args()
torch.set_num_threads(4)
ds, bb = paths.SETTINGS[a.setting]
factual, existed = {"cf_existed": (0, 1), "cf_nonexisted": (0, 0), "fac_existed": (1, 1), "fac_nonexisted": (1, 0)}[a.kind]
sign = 1.0 if factual == existed else -1.0
fid = lambda o: sign / (1 + math.exp(-sign * o)) if not factual else o
base = {"scorer": "packets", "canon": 1, "fast_tgn": 1, "tgn_pairs": 1, "tgn_bidir": 2, "mobius": 1,
        "device": a.device, "native_device": a.device}
if factual:
    base.update(bidir=1, density_feats=1, allow_empty=1)
refs = {}
for spec in a.ref:
    name, rest = spec.split("=", 1)
    run, var = rest.split("#")
    d = pathlib.Path(run) / "runs" / var / f"{a.setting}__{a.kind}__phi{a.phi}"
    refs[name] = {}
    for p in d.glob("shard*.jsonl"):
        if "_" in p.stem.replace("shard", ""):      # skip non-dev shards (shardNNN_split)
            continue
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                refs[name][r["case_id"]] = (r["best_objective_logit"], r["seconds"])
cfgs = json.loads(a.configs)
cases = [c for c in plan.load_plan(a.setting, a.kind)["cases"] if c["split"] == "dev"][a.start:a.start + a.n]
runners = {k: standalone_adapter.StandaloneRunner(k, ds, bb, a.kind, float(a.phi), **dict(base, **v)) for k, v in cfgs.items()}
res = {k: [] for k in list(cfgs) + list(refs)}
for c in cases:
    row, objs = [], {}
    for k, r in runners.items():
        rec = r.run_case(c)
        objs[k] = rec["best_objective_logit"]
        res[k].append((fid(objs[k]), rec["seconds"]))
        row.append(f"{k} {objs[k]:+.3f} ({rec['seconds']:.1f}s)")
    for k, ref in refs.items():
        o, s = ref.get(c["case_id"], (float("nan"), float("nan")))
        res[k].append((fid(o) if o == o else float("nan"), s))
        row.append(f"{k} {o:+.3f}")
    print(c["case_id"].split("/")[-1], " | ".join(row), flush=True)
first = list(cfgs)[0]
for k, v in res.items():
    f = np.array([x[0] for x in v]); s = np.array([x[1] for x in v])
    d = f - np.array([x[0] for x in res[first]])
    ok = ~np.isnan(d)
    print(f"{k:10s} mean fid-proxy {np.nanmean(f):+.5f}  vs {first}: {np.nanmean(d):+.5f} "
          f"W/T/L {(d[ok] > 1e-6).sum()}/{(abs(d[ok]) <= 1e-6).sum()}/{(d[ok] < -1e-6).sum()}  sec {np.nanmean(s):.1f}")
