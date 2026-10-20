"""Per-case diagnostics of ours vs a baseline on dev cases (local check)."""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from bench import host, plan, baselines, ours, paths
setting, kind, n, phi, base_m, plans_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], pathlib.Path(sys.argv[6])
extra = dict(kv.split('=') for kv in sys.argv[7:])
extra = {k: (float(v) if '.' in v else int(v)) if v.replace('.','').isdigit() else v for k, v in extra.items()}
dataset, backbone = paths.SETTINGS[setting]
cases = [c for c in plan.load_plan(setting, kind, plans_dir)['cases'] if c['split'] == 'dev'][:n]
cfg, events, model = host.get_model(dataset, backbone)
o = ours.OursRunner('ours', dataset, backbone, kind, phi, **extra)
b = baselines.BaselineRunner(base_m, dataset, backbone, kind, phi, 'scratch_dev')
def fid(c, kept):
    with torch.no_grad():
        pf = float(model.get_prob(*host.inputs(c['target']), edge_idx_preserve_list=c['candidates'])[0])
        pe = float(model.get_prob(*host.inputs(c['target']), edge_idx_preserve_list=kept)[0])
    return baselines.fidelity_of(kind, pf, pe)
F, G = [], []
for c in cases:
    ro = o.run_case(c); rb = b.run_case(c)
    fo, fb = fid(c, ro['kept']), fid(c, rb['kept'])
    F.append(fo); G.append(fb)
    # surrogate prediction for the baseline's set
    N = len(c['candidates']); pos = {e:i for i,e in enumerate(c['candidates'])}
    flips_b = tuple(sorted(pos[e] for e in rb['explanation'])) if o.factual == 0 else tuple(sorted(pos[e] for e in rb['kept']))
    sb = o._scores([flips_b], N)[0]; so = ro['best_objective_logit']
    print(f"{c['case_id'][-12:]} N={N:3d} cap={ro['cap']:2d} ours={fo:.4f} (size {ro['explanation_size']}) {base_m}={fb:.4f} (size {rb['explanation_size']}) "
          f"surr_rho={ro['surrogate_spearman_on_evaluated']:.3f} mae={ro['surrogate_mae_on_evaluated']:.3f} best@{ro['best_found_at_eval']} "
          f"surr(base set)={sb:.3f} ours_obj={so:.3f} pool={ro['pool_size']} masked={ro['n_masked_events']}/{ro['n_masked_in_explanation']} t={ro['seconds']:.1f}s beam={ro['beam_seconds']:.1f}s", flush=True)
print('mean ours', np.mean(F), base_m, np.mean(G))
