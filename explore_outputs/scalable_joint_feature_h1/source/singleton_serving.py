"""End-to-end request serving with exact native singletons shared across panels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
import torch
from workload import ROOT, panels
from native_h1 import get_context

@torch.no_grad()
def serve(job):
    q,s=job
    menu=[p for p in panels('test') if p['query']==q];units={}
    for p in menu:
        for j,e in enumerate(p['events']):
            cols=np.array(p['columns'][8*j:8*(j+1)])%172
            if e in units:assert np.array_equal(cols,units[e])
            units[e]=cols
    start=time.perf_counter();build=compute=0.;rows=0;credits={}
    for event,cols in units.items():
        t=time.perf_counter();fn=get_context(s,q,(event,));build+=time.perf_counter()-t
        t=time.perf_counter();values=fn.x.repeat(len(cols),1)
        values[torch.arange(len(cols)),cols]=fn.ref[cols]
        score=(fn.native-fn(values)).numpy()
        compute+=time.perf_counter()-t;rows+=len(cols)
        credits[event]=score
    estimates=[]
    for p in menu:
        a=np.concatenate([credits[e] for e in p['events']])
        masks=np.array([g['mask'] for g in p['groups']])
        estimates.append(((masks[:,None]>>np.arange(16))&1)@a)
    elapsed=time.perf_counter()-start
    err=0.
    for p,v in zip(menu,estimates):
        old=np.load(ROOT/'runs/test'/str(q)/f'seed{s}'/p['panel']/'predictions.npz')['singletons']
        err=max(err,max(abs(old-v)))
    assert err<1e-8
    return dict(query=q,seed=s,n_unique_donors=len(units),requests=sum(map(len,estimates)),rows=rows,setup_s=build,
                compute_s=compute,total_s=elapsed,score_error=err,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    torch.set_num_threads(1)
    jobs=[(q,s) for q in sorted({p['query'] for p in panels('test')}) for s in [11,29,47]]
    with ProcessPoolExecutor(max_workers=4) as pool:out=list(pool.map(serve,jobs))
    pd.DataFrame(out).to_csv(ROOT/'tables/test_singleton_serving.csv',index=False)
