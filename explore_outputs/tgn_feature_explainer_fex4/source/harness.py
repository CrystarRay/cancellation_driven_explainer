"""Shared scorer, selection seals and native forward intervention evaluator for FEX4."""
from pathlib import Path
import argparse,hashlib,json,resource,sys,time
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
F3=ROOT.parent/'autonomous_tgn_feature_explainer_fex3'
sys.path.append(str(F3/'source'))
from run import Calls,KS,dump,digest,evaluate,rank,score as general_score,stability_input
from revisions import corrected_midpoint
FEATURES=172

def load_fn(split,seed,q):
    if split=='dev':
        from model_data import load_context
        return load_context(seed,q,2)
    from contexts import load_context
    return load_context(seed,q)

def roster(split):
    if split=='dev':
        return pd.read_csv(F3/'cohort.csv').query('split=="dev"').sort_values('batch')
    frame=pd.read_csv(ROOT/'cohort.csv')
    if 'split' in frame:frame=frame[frame.split.isin(['test','heldout','confirmation'])]
    return frame.sort_values('batch')

def calc(fn,oracle,x,ref,seed,q,phase,part='all',new_method=None):
    from published import score as published
    from agop import score as agop
    values={};cost={};diag={}
    def measured(name,func):
        t=time.perf_counter();before=oracle.counts()
        val=func();cost[name]=[time.perf_counter()-t,*(oracle.counts()-before)];values[name]=val
    if part=='all':
        values,cost,diag=general_score(oracle,x,ref,q,seed,2)
        measured('v1',lambda:corrected_midpoint(oracle,x,ref))
    if new_method and new_method not in values:
        measured(new_method,lambda:agop(oracle,x,ref,q,seed,new_method))
    scores,prof,extras=published(oracle,x,ref,q)
    values.update(scores);cost.update(prof);diag.update(extras)
    assert all(np.shape(a)==(344,) and np.isfinite(a).all() for a in values.values())
    return values,cost,diag

class Swapped:
    """Reference-equivalent reordering, including when score generation receives a batch."""
    def __init__(self,fn):self.fn=fn;self.events=list(reversed(fn.events))
    def __call__(self,x):return self.fn(x.reshape(-1,2,172).flip(1).reshape(-1,344))
def swap(x):return x.reshape(2,172)[::-1].ravel().copy()

def generate(split,seed,q,n,method=None):
    folder=ROOT/'runs'/split/f'seed{seed}'/str(q);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'lock.json').exists():return
    fn=load_fn(split,seed,q);x=fn.x.numpy().ravel();ref=fn.ref.numpy().ravel()
    base=Calls(fn);out={};rows=[];profiles=[];metadata=[]
    for state in ['original']+(['perturbed'] if n<2 and split=='test' else [])+(['reordered'] if n==0 and split=='test' else []):
        r=ref.copy();operand=x.copy();oracle=base
        if state=='perturbed':operand=stability_input(x,r,2,q)
        elif state=='reordered':
            operand,r=swap(x),swap(r);oracle=Calls(Swapped(fn))
        if split=='dev':
            # Reuse FEX3's sealed actual gradients and standard baseline measurements.
            values,cost,diag=calc(fn,oracle,operand,r,seed,q,'dev',part='published',new_method=None)
        else:
            values,cost,diag=calc(fn,oracle,operand,r,seed,q,split,new_method=method)
        for key,val in values.items():
            val=swap(val) if state=='reordered' else val
            out[state+'_'+key]=val;order=rank(val)
            for k in KS:
                ix=order[:k].tolist()
                rows.append(dict(state=state,method=key,k=k,indices=ix,features=[[int(fn.events[j//172]),j%172] for j in ix]))
        for name,c in cost.items():profiles.append([state,name,*c])
        for key,value in diag.items():
            try:a=np.asarray(value)
            except (TypeError,ValueError):continue
            if np.issubdtype(a.dtype,np.number):out['diagnostic_'+state+'_'+key]=a
        metadata.append(dict(state=state,original=float(oracle.val(operand)[0]),reference=float(oracle.val(r)[0])))
    np.savez_compressed(folder/'scores.npz',**out,x=x,ref=ref)
    dump(folder/'selections.json',rows)
    pd.DataFrame(profiles,columns=['state','method','seconds','forward_rows','reverse_calls','reverse_rows']).to_csv(folder/'cost.csv',index=False)
    dump(folder/'observations.json',metadata)
    dump(folder/'lock.json',dict(scores=digest(folder/'scores.npz'),selections=digest(folder/'selections.json'),events=list(fn.events),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

def assess(split,seed,q):
    folder=ROOT/'runs'/split/f'seed{seed}'/str(q)
    if (folder/'evaluated.json').exists():return
    fn=load_fn(split,seed,q);oracle=Calls(fn);tick=time.perf_counter()
    lock=json.loads((folder/'lock.json').read_text());assert digest(folder/'selections.json')==lock['selections'] and digest(folder/'scores.npz')==lock['scores']
    with np.load(folder/'scores.npz') as archive:
        x=archive['x'];ref=archive['ref'];a={k:archive[k] for k in archive.files if k.startswith(('original_','perturbed_','reordered_'))}
    sel=json.loads((folder/'selections.json').read_text());chosen={(s['method'],s['k']):s['indices'] for s in sel if s['state']=='original'}
    y=oracle.val(x)[0];measured=evaluate(oracle,x,ref,chosen,y)
    df=pd.DataFrame([dict(method=m,k=k,**d) for m,k,d in measured])
    df.to_csv(folder/'fidelity.csv',index=False)
    obs={row['state']:row['original'] for row in json.loads((folder/'observations.json').read_text())}
    stability=[]
    for s in sel:
        state,m,k=s['state'],s['method'],s['k']
        if state=='original':continue
        d=obs[state]-y
        if state=='reordered':assert abs(d)<1e-9
        top=set(chosen[m,k]);alt=set(s['indices'])
        z=a['original_'+m];v=a[state+'_'+m]
        stability.append(dict(state=state,method=m,k=k,jaccard=len(top&alt)/len(top|alt),cosine=z@v/max(1e-30,np.linalg.norm(z)*np.linalg.norm(v)),max_score_change=max(abs(z-v)),logit_change=d,eligible=abs(d)<=.01))
    if stability:pd.DataFrame(stability).to_csv(folder/'stability.csv',index=False)
    dump(folder/'evaluated.json',dict(seconds=time.perf_counter()-tick,forward_rows=oracle.forwards,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
def main():
    p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('stage',choices=['select','measure']);p.add_argument('seed',type=int);p.add_argument('--shard',type=int,default=0);p.add_argument('--nshards',type=int,default=1);args=p.parse_args()
    assert args.split in ('dev','test')
    tab=roster(args.split)
    method=None
    if args.split=='test':method=json.loads((ROOT/'final_lock.json').read_text())['other_agop_method']
    if args.stage=='measure':
        assert all((ROOT/'runs'/args.split/f'seed{s}'/str(q)/'lock.json').exists() for s in (11,29,47) for q in tab['query'])
    for i,q in enumerate(tab['query']):
        if i%args.nshards!=args.shard:continue
        if args.stage=='select':generate(args.split,args.seed,q,i,method)
        else:assess(args.split,args.seed,q)
if __name__=='__main__':main()
