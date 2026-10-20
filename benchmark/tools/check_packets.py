import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import time, sys, numpy as np, torch, contextlib, io
from bench import host, plan, targets, packets
torch.set_num_threads(4)
dataset = sys.argv[1]; rows = [int(x) for x in sys.argv[2].split(',')]
short = {'wikipedia':'wiki','reddit':'reddit'}[dataset]
for backbone in ['tgat','tgn']:
    cfg, events, model = host.get_model(dataset, backbone)
    base = host.make_explainer(model, cfg, events)
    for kind, mode in [('cf_existed','delete'), ('cf_nonexisted','delete'), ('fac_existed','keep'), ('fac_nonexisted','keep')]:
        lst,_ = targets.native_list(dataset, backbone, kind)
        for row in rows:
            case = plan.case_record(model, cfg, events, base, f'{backbone}_{short}', kind, lst[row], 'x','dev','native',row)
            cands = np.array(case['candidates']); N = len(cands)
            t0=time.time(); eng = packets.engine_for(model, case, mode, 'cuda'); t1=time.time()
            def native(flipmask):
                kept = cands[~flipmask] if mode=='delete' else cands[flipmask]
                with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
                    return float(model.get_prob(*host.inputs(case['target']), edge_idx_preserve_list=list(kept), logit=True)[0])
            F0 = np.zeros((1,N),bool); S = np.eye(N, dtype=bool)
            g0 = eng.predict(torch.as_tensor(F0)).cpu().numpy(); gs = eng.predict(torch.as_tensor(S)).cpu().numpy()
            f0 = native(F0[0]); fs = np.array([native(S[i]) for i in range(N)])
            rng = np.random.default_rng(0); k = max(1,int(0.2*N))
            R = np.zeros((40,N),bool)
            for i in range(40): R[i, rng.choice(N, size=rng.integers(min(2,N),k+1) if k>=2 else 1, replace=False)] = True
            t2=time.time(); gr = eng.predict(torch.as_tensor(R)).cpu().numpy(); t3=time.time(); fr = np.array([native(R[i]) for i in range(40)]); t4=time.time()
            rk = lambda x: np.argsort(np.argsort(x))
            print(backbone, kind, row, 'N',N,'C',eng.C,'init %.2fs'%(t1-t0), 'empty %.1e'%abs(g0[0]-f0), 'single %.1e'%np.abs(gs-fs).max(),
                  'multiMAE %.4f'%np.abs(gr-fr).mean(), 'rho %.3f'%np.corrcoef(rk(gr), rk(fr))[0,1], 'range %.2f'%(fr.max()-fr.min()), 'surr40 %.3fs native40 %.3fs'%(t3-t2,t4-t3), flush=True)
