"""Separate score generation, selection sealing, and forward evaluation for FEX3."""
import argparse
import hashlib
import json
import time
import resource
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from numpy.polynomial.legendre import leggauss

ROOT=Path(__file__).resolve().parents[1]
GEOM=ROOT.parent/'tgn_feature_discovery_fex2/raw'
FEX1=ROOT.parent/'historical_feature_explainer_fex1'
KS=(4,8,16,32)
def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda a:a.item())+'\n')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

class Calls:
    def __init__(self,fn):
        self.fn=fn
        self.forwards=self.backwards=self.backward_rows=0
    def val(self,x):
        x=np.atleast_2d(x)
        with torch.no_grad():
            result=[self.fn(batch).detach().numpy().ravel() for batch in torch.tensor(x,dtype=torch.float64).split(16)]
        self.forwards+=len(x)
        return np.concatenate(result)
    def grad(self,x):
        x=np.atleast_2d(x);parts=[]
        for batch in torch.tensor(x,dtype=torch.float64).split(16):
            batch=batch.requires_grad_()
            y=self.fn(batch)
            parts.append(torch.autograd.grad(y.sum(),batch)[0].detach().numpy())
            self.backwards+=1
        self.forwards+=len(x);self.backward_rows+=len(x)
        return np.concatenate(parts)
    def counts(self):return np.array([self.forwards,self.backwards,self.backward_rows])

def path_slopes(oracle,ref,x,n):
    t,w=leggauss(n)
    return (w*.5)@oracle.grad(ref+(t[:,None]+1)*.5*(x-ref))

def perm_owen(oracle,x,ref,query):
    level=len(x)//172
    rng=np.random.default_rng([294527,int(query),level])
    active=np.where(x!=ref)[0];P=len(active)
    if not P:return np.zeros_like(x),np.zeros_like(x)
    samples=[]
    for _ in range(2):
        order=np.concatenate([rng.permutation(active[active//172==i]) for i in range(level)])
        for perm in (order,order[::-1]):
            xs=np.broadcast_to(ref,(P+1,len(x))).copy()
            positions=np.arange(P+1)[:,None]>np.arange(P)[None,:]
            xs[:,perm]+=positions*(x-ref)[perm]
            f=oracle.val(xs);v=np.zeros_like(x);v[perm]=np.diff(f);samples.append(v)
    first=np.mean(samples[:2],axis=0);second=np.mean(samples[2:],axis=0)
    return (first+second)/2,(first-second)/2

def score(oracle,x,ref,query,seed,level):
    values={};profiles={};diagnostics={}
    def measured(name,fn):
        tick=time.perf_counter();before=oracle.counts();out=fn()
        profiles[name]=[time.perf_counter()-tick,*(oracle.counts()-before)]
        return out
    dx=x-ref
    g=measured('gradient',lambda:oracle.grad(x)[0]);values['gradient']=g
    values['gradinput']=measured('gradinput',lambda:g*dx)
    values['distance']=measured('distance',lambda:dx)
    values['midpoint']=measured('midpoint',lambda:oracle.grad((x+ref)/2)[0]*dx)
    values['ig16']=measured('ig16',lambda:path_slopes(oracle,ref,x,16)*dx)
    def ablation():
        active=np.flatnonzero(dx);rows=np.broadcast_to(x,(len(active)+1,len(x))).copy()
        rows[np.arange(len(active)),active]=ref[active]
        f=oracle.val(rows);out=np.zeros_like(x);out[active]=f[-1]-f[:-1];return out
    values['ablation']=measured('ablation',ablation)
    values['owen4'],diagnostics['owen_half_difference']=measured('owen4',lambda:perm_owen(oracle,x,ref,query))
    with np.load(GEOM/f'seed{seed}/geometry.npz') as cache:
        for m in ('agop','cov','pca'):
            U=cache[m+'_basis'][:,:16]
            values[m]=measured(m,lambda:((g.reshape(level,172)@U)@U.T).ravel()*dx)
    return values,profiles,diagnostics

def rank(a):return np.lexsort((np.arange(len(a)),-np.abs(a)))
def stability_input(x,ref,level,query):
    ids=pd.read_csv(FEX1/'cohort.csv').query('split=="fit"').event.to_numpy()
    features=np.load('/home/chenruizhang/projects/new_direction_for_tgnn/assets/wikipedia/edge_features.npy',mmap_mode='r')
    target=np.concatenate([features[ids[(query+l)%len(ids)]] for l in range(level)])
    diff=target-x
    return x+diff*min(1,.03/max(np.linalg.norm(diff),1e-15))

def evaluate(oracle,x,ref,selected,y):
    unique={tuple(sorted(ix)) for ix in selected.values()}
    groups=sorted(unique);rows=[];meta=[];delta=x-ref;dose=min(1,.05*np.linalg.norm(delta))
    for ix in groups:
        ix=list(ix);drop=x.copy();drop[ix]=ref[ix];keep=ref.copy();keep[ix]=x[ix]
        n=np.linalg.norm(x-drop)
        rows.extend((drop,keep,x-dose*(x-drop)/n if n else x))
        meta.append(n)
    f=oracle.val(rows).reshape(-1,3)
    table={}
    for ids,n,(drop,keep,matched) in zip(groups,meta,f):
        table[ids]=dict(original=y,removed=drop,retained=keep,signed=y-drop,comp=abs(y-drop),suff=abs(y-keep),matched=abs(y-matched) if n else np.nan,drop_norm=n,dose=dose)
    return [(m,k,table[tuple(sorted(ix))]) for (m,k),ix in selected.items()]

def run_query(split,phase,seed,query,stability):
    from model_data import load_context
    if split=='test':
        assert (ROOT/'candidate_lock.json').exists()
    dest=ROOT/'runs'/split/f'seed{seed}'/str(query)/phase
    dest.mkdir(parents=True,exist_ok=True)
    for level in (1,2):
        p=dest/f'L{level}';p.mkdir(exist_ok=True)
        if (p/'completed.json').exists():continue
        tick=time.perf_counter();fn=load_context(seed,query,level)
        oracle=Calls(fn);x=fn.x.detach().numpy().ravel().copy();ref=fn.ref.detach().numpy().ravel().copy()
        xp=stability_input(x,ref,level,query) if stability else None
        scores={};aux={};profiles=[];selections={};stables=[]
        for state,operand in [('original',x)]+([('perturbed',xp)] if stability else []):
            if phase=='base':
                vals,perf,extra=score(oracle,operand,ref,query,seed,level);ranks={m:rank(a) for m,a in vals.items()}
            else:
                from revisions import candidate
                vals,perf,extra,ranks=candidate(oracle,operand,ref,query,seed,level,phase,state,dest.parent/'base'/f'L{level}')
            for m,a in vals.items():
                assert np.isfinite(a).all()
                scores[f'{state}_{m}']=a
                for k in KS:selections[state,m,k]=list(map(int,ranks[m][:k]))
            for m,items in perf.items():
                profiles.append([state,m,*items])
            for m,a in extra.items():aux[state+'_'+m]=a
        np.savez_compressed(p/'scores.npz',x=x,reference=ref,**scores,**aux)
        rows=[dict(state=state,method=m,k=k,indices=ix,features=[[int(fn.events[j//172]),j%172] for j in ix]) for (state,m,k),ix in selections.items()]
        dump(p/'selections.json',rows);seal=digest(p/'selections.json')
        dump(p/'lock.json',dict(selection_sha256=seal,score_sha256=digest(p/'scores.npz'),events=list(map(int,fn.events))))
        pd.DataFrame(profiles,columns=['state','method','seconds','forward_rows','reverse_calls','reverse_rows']).to_csv(p/'cost.csv',index=False)
        f,y=oracle.val([ref,x])
        if level==2:
            a=ref.copy();a[:172]=x[:172];b=ref.copy();b[172:]=x[172:]
            a,b=oracle.val([a,b]);totals=[.5*(a-f+y-b),.5*(b-f+y-a)]
        else:totals=[y-f]
        diag=[]
        for m in vals:
            score0=scores['original_'+m]
            for j,z in enumerate(totals):
                diag.append((m,int(fn.events[j]),f,y,z,score0[172*j:172*(j+1)].sum()))
            if stability:
                b=scores['perturbed_'+m]
                for k in KS:
                    ix=set(selections['original',m,k]);jx=set(selections['perturbed',m,k])
                    stables.append([m,k,len(ix&jx)/len(ix|jx),score0@b/max(1e-20,np.linalg.norm(score0)*np.linalg.norm(b))])
        pd.DataFrame(diag,columns='method event reference original event_owen_total attribution_total'.split()).to_csv(p/'event_totals.csv',index=False)
        if stability:
            dif=float(oracle.val(xp)[0]-y);df=pd.DataFrame(stables,columns=['method','k','jaccard','cosine'])
            df['logit_change']=dif;df['eligible']=abs(dif)<=.01;df.to_csv(p/'stability.csv',index=False)
        result=evaluate(oracle,x,ref,{(m,k):ix for (state,m,k),ix in selections.items() if state=='original'},y)
        pd.DataFrame([dict(method=m,k=k,**d) for m,k,d in result]).to_csv(p/'fidelity.csv',index=False)
        assert digest(p/'selections.json')==seal
        dump(p/'completed.json',dict(seconds=time.perf_counter()-tick,counts=oracle.counts().tolist(),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['dev','test']);parser.add_argument('phase');parser.add_argument('seed',type=int);parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    a=parser.parse_args();roster=pd.read_csv(ROOT/'cohort.csv');ids=roster[roster.split==a.split].sort_values('batch')['query'].to_list()
    for idx,q in enumerate(ids):
        if idx%a.shards==a.shard:run_query(a.split,a.phase,a.seed,q,idx<2)
