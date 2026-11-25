"""Locked FEX4 historical feature contexts. Development reuses the qualified FEX3 cache."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
FEX3=EXP/'autonomous_tgn_feature_explainer_fex3'
sys.path.insert(0,str(FEX3/'source'))
import model_data as m3

def save(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda x:x.item())+'\n')

def registries():
    items=json.loads((EXP/'gradient_selection_v1/EXCLUSION_SOURCES.json').read_text())
    return [Path(i['path']) for i in items]+[
        EXP/'agop_weight_geometry_r0/COHORT.csv',EXP/'gradient_selection_v1/cohort.csv',
        EXP/'gate_conditioned_geometry_r0/seed11/observations.csv',
        EXP/'gate_conditioned_geometry_r0/pilot/observations.csv',
        EXP/'tgn_feature_explainer_fex0/cohort.csv',EXP/'historical_feature_explainer_fex1/cohort.csv',
        EXP/'tgn_feature_discovery_fex2/cohort.csv',FEX3/'cohort.csv']

def prepare():
    pairs,ids,used_batches=set(),set(),set()
    for p in registries():
        tab=pd.read_csv(p)
        if 'dataset' in tab:tab=tab[tab.dataset=='wikipedia']
        pairs.update(zip(tab.source,tab.destination))
        if 'batch' in tab:used_batches.update(tab.batch.dropna().astype(int))
        for col in ('edge','event_id','anchor_edge','event','query','source_message','destination_message','update_edge','raw_event'):
            if col in tab:ids.update(pd.to_numeric(tab[col],errors='coerce').dropna().astype(int))
    data=m3.Dataset()
    groups=data.train_batches+data.val_batches+data.batches(data.test)
    test_start=len(data.train_batches)+len(data.val_batches)
    test=[]
    for block,span in enumerate(np.array_split(np.arange(test_start+1,len(groups)),12)):
        order=sorted(np.roll(span,-(len(span)//2)),key=lambda i:i in used_batches)
        for batch in order:
            s,d,t,e=groups[batch-1]
            src=dict(zip(s,range(len(e))));dst=dict(zip(d,range(len(e))))
            for u,v,ts,q in zip(*groups[batch]):
                if (u,v) in pairs or ts<=t.max() or u not in src or v not in dst:continue
                j,h=src[u],dst[v]
                if e[j]==e[h] or {q,e[j],e[h]}&ids:continue
                test.append(dict(split='test',block=block,batch=batch,source=u,destination=v,time=ts,query=q,source_message=e[j],destination_message=e[h],source_event_time=t[j],destination_event_time=t[h],source_event_partner=d[j],destination_event_partner=s[h],previously_sampled_batch=batch in used_batches))
                ids.update([q,e[j],e[h]]);pairs.add((u,v));break
            else:continue
            break
        else:raise ValueError(('no eligible target',block))
    dev=pd.read_csv(FEX3/'cohort.csv').query('split=="dev"')
    out=ROOT/'cohort.csv'
    pd.concat((dev,pd.DataFrame(test)),ignore_index=True).to_csv(out,index=False)
    save(ROOT/'cohort_lock.json',dict(sha256=m3.digest(out),development='Reuse the eight FEX3 development queries and dependency snapshots.',confirmation='Partition valid test batch numbers into 12 chronological blocks. Cycle from the middle within a block, preferring previously unsampled batches. Select the first positive target with a strictly earlier committed batch and both endpoints having distinct last-event IDs there. Exclude prior registered target endpoint pairs, query IDs, and donor IDs. No measured outcome was accessed.',registries={str(p):m3.digest(p) for p in registries()}))

def load_context(seed,query):
    """Return the exact frozen function for 344 flattened original event coordinates."""
    path=ROOT/'cohort.csv'
    assert m3.digest(path)==json.loads((ROOT/'cohort_lock.json').read_text())['sha256']
    row=pd.read_csv(path).set_index('query').loc[int(query)]
    if row['split']=='dev':return m3.load_context(seed,query,2)
    folder=ROOT/'contexts'/f'seed{seed}'
    qualified=json.loads((folder/'qualification.json').read_text())
    assert qualified['qualified'] and qualified['cohort_sha256']==m3.digest(path)
    with np.load(folder/f'q{query}.npz') as a:vals={k:a[k] for k in a.files}
    return m3.EventFeatures(m3.inference_model(int(seed)),vals,int(seed),2)

def native_substitution(net,before,old,batch,q,donors,x):
    saved=net.edge_raw_features[donors].clone()
    try:
        net.edge_raw_features[donors]=x.reshape(2,172)
        mem,_=m3.replay_step(net,before,old,batch)
        return m3.native(net,mem,q)
    finally:net.edge_raw_features[donors]=saved

def extract(seed):
    final=ROOT/'final_lock.json'
    if not final.is_file():raise RuntimeError('Register final_lock.json before confirmation extraction.')
    roster=pd.read_csv(ROOT/'cohort.csv').query('split=="test"').sort_values('batch')
    assert m3.digest(ROOT/'cohort.csv')==json.loads((ROOT/'cohort_lock.json').read_text())['sha256']
    folder=ROOT/'contexts'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter();checks=[]
    data=m3.Dataset();net,ck=m3.model(data,seed,1985,'cpu')
    assert ck['step']==1985 and ck['precision']=='repaired-mask full-float64'
    weights=m3.parameter_hash(net)
    assert net.edge_raw_features.data_ptr()==net.embedding_module.edge_features.data_ptr()
    finder=data.finder(pd.concat([data.train,data.val,data.test]));net.set_neighbor_finder(finder)
    groups=data.train_batches+data.val_batches+data.batches(data.test)
    state=torch.load(FEX3/'contexts'/f'seed{seed}'/'dev_state.pt',map_location='cpu',weights_only=True)
    assert state['checkpoint']==ck['sha256'] and state['cohort']==m3.digest(FEX3/'cohort.csv')
    mem,old,previous=state['mem'],state['last'],state['batch'];replay_seconds=0.
    for q in roster.to_dict('records'):
        b=q['batch'];group=groups[b-1];donors=[q['source_message'],q['destination_message']]
        t=time.perf_counter()
        with torch.no_grad():
            for batch in groups[previous:b-1]:mem,old=m3.replay_step(net,mem,old,batch)
            before,last=mem,old;mem,old=m3.replay_step(net,before,last,group);previous=b
            arrays=m3.capture_arrays(net,mem,before,last,group,q,finder,donors)
            original=m3.native(net,mem,q)
        replay_seconds+=time.perf_counter()-t
        fn=m3.EventFeatures(net,arrays,seed,2);x=fn.x.clone().requires_grad_()
        val=fn(x[None]);g=torch.autograd.grad(val.sum(),x)[0]
        gm=torch.autograd.grad(fn(x[None],readout=False).sum(),x)[0]
        gc=torch.autograd.grad(fn(x[None],memory=False).sum(),x)[0]
        rng=np.random.default_rng([81474,int(q['query'])]);v=torch.as_tensor(rng.normal(size=344));v/=torch.linalg.vector_norm(v)
        mask=rng.random(344)<.26
        partial=x.detach().clone();partial[mask]=fn.ref[mask]
        with torch.no_grad():
            yy=fn(torch.stack((x+1e-5*v,x-1e-5*v,fn.ref,partial)))
            native_ref=native_substitution(net,before,last,group,q,donors,fn.ref)
            native_partial=native_substitution(net,before,last,group,q,donors,partial)
        err=(abs(val.item()-original),abs(yy[2].item()-native_ref),abs(yy[3].item()-native_partial),abs(((yy[0]-yy[1])/2e-5-g@v).item()),(g-gc-gm).abs().max().item())
        checks.append(dict(query=q['query'],seed=seed,native=original,original_error=err[0],reference_error=err[1],partial_error=err[2],fd_error=err[3],path_add_error=err[4],direct_slots=json.dumps(fn.slots),memory_recipients=json.dumps(fn.recipients),memory_norm=gm.norm().item(),readout_norm=gc.norm().item()))
        pd.DataFrame(checks).to_csv(folder/'checks.csv',index=False)
        if not np.isfinite(err).all() or max(err[:3])>1e-8 or err[3]>1e-5 or err[4]>1e-9:raise ValueError(checks[-1])
        np.savez_compressed(folder/f'q{q["query"]}.npz',**arrays)
    assert weights==m3.parameter_hash(net)==ck['parameter_hash']
    save(folder/'qualification.json',dict(qualified=True,cohort_sha256=m3.digest(ROOT/'cohort.csv'),checkpoint_sha256=ck['sha256'],weights_sha256=weights,registry_checks_sha256=m3.digest(folder/'checks.csv'),final_lock_sha256=m3.digest(final),seed=seed,total_seconds=time.perf_counter()-t0,replay_capture_seconds=replay_seconds))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('command',choices=['prepare','extract']);cli.add_argument('seed',nargs='?',type=int)
    a=cli.parse_args()
    if a.command=='prepare':prepare()
    else:extract(a.seed)
