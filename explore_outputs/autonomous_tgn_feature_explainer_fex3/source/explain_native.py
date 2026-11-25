"""Midpoint and event-corrected historical feature explanations for eligible native Wikipedia query event IDs."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from model_data import ROOT, Dataset, EventFeatures, capture_arrays, empty, load_context, model, native, replay_step
from revisions import corrected_midpoint
from run import Calls, rank

def fresh_context(query,seed,level):
    """Find an eligible native query and evaluate its exact historical dependency cut."""
    data=Dataset()
    groups=data.train_batches+data.val_batches+data.batches(data.test)
    hit=next(((i,int(p[0])) for i,batch in enumerate(groups) if len(p:=np.flatnonzero(batch[3]==query))),None)
    if hit is None:raise ValueError(f'{query} is outside the native replay stream, including its training omissions.')
    k,j=hit
    if k==0:raise ValueError('The query has no preceding native commit.')
    batch=groups[k-1]
    src,dst,ts,_=groups[k]
    u=int(src[j]);v=int(dst[j]);t=float(ts[j])
    if t<=batch[2].max():raise ValueError('The query timestamp must strictly exceed the preceding batch maximum.')
    candidates=[np.flatnonzero(batch[0]==u)]
    if level==2:candidates.append(np.flatnonzero(batch[1]==v))
    if any(len(p)==0 for p in candidates):raise ValueError('A required endpoint had no event in the preceding native batch.')
    donors=np.array([batch[3][p[-1]] for p in candidates])
    if len(set(donors))!=level:raise ValueError('Level 2 requires distinct last events for source and destination. This query supports Level 1.')
    q=dict(query=query,source=u,destination=v,time=t)
    net,_=model(data,seed,1985,'cpu')
    finder=data.finder(pd.concat([data.train,data.val,data.test]))
    net.set_neighbor_finder(finder)
    with torch.no_grad():
        mem,last=empty(net)
        for group in groups[:k-1]:mem,last=replay_step(net,mem,last,group)
        before,old=mem,last;mem,_=replay_step(net,before,old,batch)
        arrays=capture_arrays(net,mem,before,old,batch,q,finder,donors)
        fn=EventFeatures(net,arrays,seed,level)
        observed=native(net,mem,q)
        f0,fref=fn(torch.stack([fn.x,fn.ref])).numpy()
        original_features=net.edge_raw_features[donors].clone()
        try:
            net.edge_raw_features[donors]=fn.ref.reshape(level,172)
            cf,_=replay_step(net,before,old,batch)
            exact_ref=native(net,cf,q)
        finally:net.edge_raw_features[donors]=original_features
    err=max(abs(observed-f0),abs(exact_ref-fref))
    if err>1e-8:raise ValueError(f'Native reconstruction failed (maximum absolute error {err}).')
    return fn,dict(target_source=u,target_destination=v,time=t,query_batch=k,logit=float(f0),reference_logit=float(fref),native_check_max_error=float(err))

def context(query,seed,level,force_replay):
    path=ROOT/'contexts'/f'seed{seed}'/f'q{query}.npz'
    if not force_replay and path.exists():
        fn=load_context(seed,query,level)
        row=pd.read_csv(ROOT/'cohort.csv').set_index('query').loc[query]
        with torch.no_grad():y,ref=fn(torch.stack([fn.x,fn.ref])).numpy()
        return fn,dict(target_source=int(row.source),target_destination=int(row.destination),time=float(row.time),query_batch=int(row.batch),logit=float(y),reference_logit=float(ref)),True
    fn,meta=fresh_context(query,seed,level)
    return fn,meta,False

def explain(query,seed,level,k,force_replay=False,method="v1"):
    if level not in (1,2) or not 1<=k<=172*level:raise ValueError('k must be within the number of available event-coordinate addresses.')
    start=time.perf_counter()
    fn,meta,cached=context(query,seed,level,force_replay)
    boundary=time.perf_counter()
    oracle=Calls(fn)
    x,ref=fn.x.numpy(),fn.ref.numpy()
    if method=="v1":
        a=corrected_midpoint(oracle,x,ref)
    elif method=="midpoint":
        a=oracle.grad((x+ref)/2)[0]*(x-ref)
    else:
        raise ValueError(f"Unknown attribution method {method}")

    elapsed=time.perf_counter()-boundary
    if method=='v1' and abs(a.sum()-(meta['logit']-meta['reference_logit']))>1e-8:raise ValueError('Event completeness check failed.')
    top=rank(a)[:k]
    events=[dict(event_id=e,signed_total=float(row.sum()),scores_by_zero_based_coordinate=row.tolist()) for e,row in zip(fn.events,a.reshape(level,172))]
    selected=[dict(rank=i+1,event_id=fn.events[j//172],feature_coordinate=int(j%172),score=float(a[j]),observed=float(fn.x[j]),reference=float(fn.ref[j])) for i,j in enumerate(top)]
    return dict(query_id=query,checkpoint_seed=seed,step=1985,level=level,cached_native_state=cached,
                method=method,**meta,events=events,top_k=selected,attribution_forward_examples=oracle.forwards,
                reverse_calls=oracle.backwards,context_seconds=boundary-start,attribution_seconds=elapsed)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('query',type=int);p.add_argument('--seed',type=int,choices=[11,29,47],default=11)
    p.add_argument('--level',type=int,choices=[1,2],default=2);p.add_argument('--k',type=int,default=8)
    p.add_argument('--method',choices=['v1','midpoint'],default='v1')
    p.add_argument('--force-replay',action='store_true',help='Replay from zero even if a registered compact snapshot exists.')
    args=p.parse_args()
    try:result=explain(args.query,args.seed,args.level,args.k,args.force_replay,args.method)
    except ValueError as err:p.error(str(err))
    json.dump(result,sys.stdout,indent=2,allow_nan=False);print()
