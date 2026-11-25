"""Exact baseline for repeated physical edit groups across the three panels."""
import functools
import json
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from native_h1 import get_context
from workload import ROOT, panels

def profile(job):
    split,q,s=job
    pset=[p for p in panels(split) if p['query']==q]
    folder=ROOT/'runs'/split/str(q)/f'seed{s}'
    seq=[];exact=[];refs={};menu={}
    for p in pset:
        score=np.load(folder/p['panel']/'predictions.npz')
        truth=np.load(folder/p['panel']/'exact.npz')
        for row,loc in enumerate(p['columns']):
            e=p['events'][loc//172]
            refs[e,loc%172]=score['ref'][row]
        for b,y in zip(score['bits'],truth['effects']):
            key=tuple(sorted((p['events'][p['columns'][i]//172],p['columns'][i]%172)
                    for i in np.flatnonzero(b & (score['x']!=score['ref']))))
            seq.append(key);exact.append(y)
            ids=tuple(sorted({e for e,_ in key}))
            if key and key not in menu.setdefault(ids,{}):menu[ids][key]=None
    cache={():0.};setup=compute=0.;batch=rows=0
    start=time.perf_counter()
    for events,groups in menu.items():
        if not groups:continue
        t=time.perf_counter();f=get_context(s,q,events);setup+=time.perf_counter()-t
        t=time.perf_counter()
        full=f.x.numpy();keys=list(groups)
        with torch.no_grad():
            for i in range(0,len(keys),12):
                part=keys[i:i+12];x=np.tile(full,(len(part),1))
                for j,key in enumerate(part):
                    for e,k in key:x[j,172*events.index(e)+k]=refs[e,k]
                scores=f.native-f(torch.from_numpy(x)).numpy()
                cache.update(zip(part,scores));batch+=1;rows+=len(part)
        compute+=time.perf_counter()-t
    t=time.perf_counter();result=np.array([cache[key] for key in seq]);lookup=time.perf_counter()-t
    end=time.perf_counter()-start
    err=max(abs(result-np.array(exact)));assert err<1e-8, (q,s,err)
    return dict(split=split,query=q,seed=s,requests=len(seq),physical_groups=len(set(seq)),
                edited_contexts=sum(bool(v) for v in menu.values()),native_rows=rows,batches=batch,
                setup_s=setup,compute_s=compute,repeat_lookup_s=lookup,total_after_loading_requests_s=end,
                max_error=err,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    split=sys.argv[1];torch.set_num_threads(1)
    jobs=[(split,q,s) for q in sorted({p['query'] for p in panels(split)}) for s in ([11] if split=='dev' else [11,29,47])]
    with ProcessPoolExecutor(max_workers=min(4,len(jobs))) as pool:
        out=list(pool.map(profile,jobs))
    pd.DataFrame(out).to_csv(ROOT/'tables'/f'{split}_cached_cost.csv',index=False)
