"""Exactness check of the packet surrogate with exact per-context tables (packets.engine_for(exact=True)) against
native forwards, next to the order-2 wave-5 surrogate, on random sets of the dev split (no held-out data).

Usage: check_exact.py SETTING KIND N_CASES [--sets 40] [--device cpu]
Prints per case: |Ec|, contexts, table build time, max/mean |surrogate - native| (logits) for exact and order-2 on
random sets with sizes uniform in 1..cap (half at the cap), and scoring throughput.
"""
import argparse, contextlib, io, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch  # noqa: E402
from bench import host, packets, paths, plan  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("setting"); ap.add_argument("kind"); ap.add_argument("n", type=int)
ap.add_argument("--sets", type=int, default=40); ap.add_argument("--device", default="cpu")
ap.add_argument("--phi", default="0.2")
a = ap.parse_args()
torch.set_num_threads(4)
ds, bb = paths.SETTINGS[a.setting]
mode = "keep" if a.kind.startswith("fac") else "delete"
cfg, events, model = host.get_model(ds, bb, a.device)
cases = [c for c in plan.load_plan(a.setting, a.kind)["cases"] if c["split"] == "dev"][: a.n]
o2 = dict(order=2, fast=True, fast_pairs=True, tgn_bidir=2, mobius=True, bidir=(mode == "keep"))
errs = {"exact": [], "order2": []}
for case in cases:
    cands = np.asarray(case["candidates"]); N = len(cands); cap = case["floor_caps"][a.phi]

    def native(x):
        kept = cands[~x] if mode == "delete" else cands[x]
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            return float(model.get_prob(*host.inputs(case["target"]), edge_idx_preserve_list=list(map(int, kept)),
                                        logit=True).detach().cpu().view(-1)[0])
    rng = np.random.default_rng(0)
    R = np.zeros((a.sets, N), bool)
    for i in range(a.sets):
        k = cap if i < a.sets // 2 else int(rng.integers(1, cap + 1))
        R[i, rng.choice(N, size=k, replace=False)] = True
    nat = np.array([native(r) for r in R])
    line = f"{case['case_id']} N={N} cap={cap}"
    for name, kw in [("exact", dict(exact=True)), ("order2", o2)]:
        t0 = time.perf_counter()
        eng = packets.engine_for(model, case, mode, a.device, **kw)
        t1 = time.perf_counter()
        g = eng.predict(torch.as_tensor(R)).double().cpu().numpy()
        big = torch.as_tensor(np.repeat(R, max(1, 2048 // a.sets), 0))
        t2 = time.perf_counter(); eng.predict(big); t3 = time.perf_counter()
        e = np.abs(g - nat); errs[name].append(e)
        line += f" | {name}: C={eng.C} build {t1 - t0:.2f}s max {e.max():.2e} mean {e.mean():.2e} {len(big) / (t3 - t2):.0f} sets/s"
    print(line, flush=True)
for k, v in errs.items():
    v = np.concatenate(v)
    print(f"{k}: max |err| {v.max():.3e}, mean {v.mean():.3e} over {len(v)} sets")
