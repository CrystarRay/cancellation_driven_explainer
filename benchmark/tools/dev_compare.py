"""Local dev check: methods on the first n dev cases of a cell; in-process replay.
Usage: dev_compare.py SETTING KIND N PHI METHODS PLANS [key=value ...]
methods: ours[:k=v;k=v], ours_add, baselines; greedy/pg also report *_floor."""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from bench import host, plan, baselines, ours, paths
setting, kind, n, phi = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
methods = sys.argv[5].split(',')
plans_dir = pathlib.Path(sys.argv[6])
def parse(v):
    try: return int(v)
    except ValueError:
        try: return float(v)
        except ValueError: return v
dataset, backbone = paths.SETTINGS[setting]
cell = plan.load_plan(setting, kind, plans_dir)
cases = [c for c in cell['cases'] if c['split'] == 'dev'][:n]
cfg, events, model = host.get_model(dataset, backbone)
def fid(c, kept):
    with torch.no_grad():
        pf = float(model.get_prob(*host.inputs(c['target']), edge_idx_preserve_list=c['candidates'])[0])
        pe = float(model.get_prob(*host.inputs(c['target']), edge_idx_preserve_list=kept)[0])
    return baselines.fidelity_of(kind, pf, pe)
res, info = {}, {}
for m in methods:
    t = time.time()
    name, _, opts = m.partition(':')
    kw = {k: parse(v) for k, v in (o.split('=') for o in opts.split(';') if o)}
    if name.startswith('ours'):
        if 'add' in name: kw.setdefault('scorer', 'additive')
        r = ours.OursRunner(m, dataset, backbone, kind, phi, **kw)
    else:
        r = baselines.BaselineRunner(name, dataset, backbone, kind, phi, 'scratch_dev')
    f, ff, calls, extra = [], [], [], []
    for c in cases:
        out = r.run_case(c)
        f.append(fid(c, out['kept'])); calls.append(out['full_forward_calls'])
        if name in ('greedy', 'pg'):
            b = out['best_evaluated_kept_within_floor_cap']
            ff.append(fid(c, b) if out['explanation_size'] > c['floor_caps'][str(phi)] else f[-1])
        if name.startswith('ours'):
            assert out['explanation_size'] <= c['floor_caps'][str(phi)]
            extra.append((out['surrogate_spearman_on_evaluated'] or 0, out['n_masked_in_explanation'], out['phase_calls'].get('A', 0), out['phase_calls'].get('B', 0)))
    res[m] = np.array(f)
    msg = f"{m:30s} mean {np.mean(f):.4f}  calls {np.mean(calls):5.0f}  sec/case {(time.time()-t)/len(cases):5.2f}"
    if ff:
        res[name + '_floor'] = np.array(ff); msg += f"  floor-cap mean {np.mean(ff):.4f}"
    if extra:
        e = np.array(extra); msg += f"  rho_eval {e[:,0].mean():.3f} masked_in_expl {e[:,1].mean():.2f} callsA/B {e[:,2].mean():.0f}/{e[:,3].mean():.0f}"
    print(msg, flush=True)
ref = methods[0]
for m in res:
    if m == ref: continue
    d = res[ref] - res[m]
    print(f"  {ref} - {m}: {d.mean():+.4f}  W/T/L {(d>1e-6).sum()}/{(abs(d)<=1e-6).sum()}/{(d<-1e-6).sum()}")
