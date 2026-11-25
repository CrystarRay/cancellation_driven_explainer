"""Independent process RSS check on the first registered confirmation context."""
import json
import resource
import sys
import time

import numpy as np
import psutil
from harness import Calls, ROOT, load_fn
from agop import score
from run import path_slopes
from revisions import corrected_midpoint

method=sys.argv[1]; seed=11; query=135462
fn=load_fn('test',seed,query); op=Calls(fn); x=fn.x.numpy().ravel(); ref=fn.ref.numpy().ravel()
if method in ('temporal_owen','kernelshap'):
    from published import author_components, run_temporal, Valuation, shap
    author_components()
    game=Valuation(op,x,ref,fn.events)
before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss=psutil.Process().memory_info().rss/1024
tick=time.perf_counter()
if method=='agop_secant': vals=score(op,x,ref,query,seed,method)
elif method=='v1':vals=corrected_midpoint(op,x,ref)
elif method=='midpoint':vals=op.grad((x+ref)/2)[0]*(x-ref)
elif method=='ig16':vals=path_slopes(op,ref,x,16)*(x-ref)
elif method=='gradinput':vals=op.grad(x)[0]*(x-ref)
elif method=='ablation':
    ids=np.flatnonzero(x-ref); xs=np.tile(x,(len(ids)+1,1));xs[np.arange(len(ids)),ids]=ref[ids]
    yy=op.val(xs);vals=np.zeros_like(x);vals[ids]=yy[-1]-yy[:-1]
elif method=='temporal_owen':vals=run_temporal(game,query,1)
elif method=='kernelshap':
    np.random.seed(np.random.SeedSequence([58214,query]).generate_state(1)[0])
    vals=shap.KernelExplainer(game.value,ref[None],link='identity').shap_values(x[None],silent=True,l1_reg=False,nsamples=752)[0]
else:raise ValueError(method)
elapsed=time.perf_counter()-tick;peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
with np.load(ROOT/f'runs/test/seed{seed}/{query}/scores.npz') as saved:
    error=float(np.max(abs(vals-saved['original_'+method])))
assert error<1e-9
print(json.dumps(dict(query=query,seed=seed,method=method,seconds=elapsed,before_maxrss_kib=before,before_resident_kib=rss,peak_rss_kib=peak,increment_in_process_high_water_kib=peak-before,score_parity=error)))
