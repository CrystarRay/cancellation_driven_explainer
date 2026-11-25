"""H0 scores and independent, ranking-sealed full-path feature interventions."""
import argparse
import hashlib
import itertools
import json
import math
import resource
import sys
import time
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from scipy.special import roots_legendre
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1]
FEX=ROOT.parent/'tgn_feature_explainer_fex4'/'source'
sys.path.append(str(FEX))
import agop
import published
SEEDS=(11,29,47)
METHODS=('gradinput','midpoint','ig','ablation','temporal_owen','kernelshap','agop')
KS=(4,8,16,32)
CATS=('direct','short','medium','long','mixed')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,z):p.write_text(json.dumps(z,indent=2,default=lambda x:x.item())+'\n')
def read(p):return json.loads(p.read_text())
def arr(t):return np.asarray(t.detach().cpu() if isinstance(t,torch.Tensor) else t,dtype=np.float64).ravel()
def ordered(v):return np.lexsort((np.arange(len(v)),-np.abs(v)))
def bootstrap(x):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    if not len(x):return [np.nan]*3
    draws=np.random.default_rng(190221).integers(len(x),size=(5000,len(x)))
    return [x.mean(),*np.quantile(x[draws].mean(1),[.025,.975])]
def spec(split):
    co=pd.read_csv(ROOT/'cohort.csv');co=co[co.split==split].sort_values('query')
    out=[]
    for q,z in co.groupby('query'):
        for e in z.itertuples():out.append((int(q),e.category,(int(e.event),)))
    eligible=sorted(co['query'].unique())[:1 if split=='dev' else 2]
    for q in eligible:
        z=co[co['query']==q].set_index('category')
        if {'direct','long'}<=set(z.index):out.append((int(q),'two',(int(z.loc['direct','event']),int(z.loc['long','event']))))
    return out
def folder(split,seed,q,cat):return ROOT/'runs'/split/f'seed{seed}'/str(q)/cat
def get_fn(s,q,events):
    from native_h0 import load_context
    return load_context(int(s),int(q),tuple(map(int,events)))
class Oracle:
    def __init__(self,fn):self.fn=fn;self.rows=self.batches=self.reverse=self.gradrows=0
    def counts(self):return np.array([self.rows,self.batches,self.reverse,self.gradrows])
    def val(self,x):
        x=torch.from_numpy(np.atleast_2d(np.asarray(x,dtype=np.float64)))
        with torch.no_grad():
            out=[]
            for batch in x.split(16):
                out.append(self.fn(batch).detach().numpy().reshape(-1));self.batches+=1
        self.rows+=len(x)
        return np.concatenate(out)
    def grad(self,x,memory=True,readout=True):
        x=torch.from_numpy(np.atleast_2d(np.asarray(x,dtype=np.float64)))
        out=[]
        for b in x.split(12):
            b=b.detach().requires_grad_()
            y=self.fn(b,memory=memory,readout=readout);g=torch.autograd.grad(y.sum(),b,allow_unused=True)[0] if y.requires_grad else None
            out.append(np.zeros_like(b.detach().numpy()) if g is None else g.detach().numpy());self.batches+=1
            self.reverse+=int(y.requires_grad)
        self.rows+=len(x);self.gradrows+=len(x)
        return np.concatenate(out)
@lru_cache(maxsize=10)
def nodes(n):return roots_legendre(n)
def ig(op,x,r,n):
    a,w=nodes(n);return (x-r)*(.5*w@op.grad(r+(a[:,None]+1)*.5*(x-r)))
def sole(op,x,r):
    n=len(x);v=np.tile(x,(n+1,1));j=np.arange(n);v[j,j]=r;f=op.val(v);return f[-1]-f[:-1]
def qualify(item):
    q,cat,ev=item;s=11;fn=get_fn(s,q,ev);op=Oracle(fn);x,r=arr(fn.x),arr(fn.ref)
    fx,fr=op.val([x,r]);old={};rows=[]
    for n in (16,32,64,128):
        for m in (n,2*n):
            if m not in old:old[m]=ig(op,x,r,m)
        err=abs(old[n].sum()-(fx-fr));rel=abs(old[n]-old[2*n]).sum()/max(.001,abs(old[2*n]).sum())
        rows.append(dict(query=q,category=cat,n=n,residual=err,atol=1e-5+.02*abs(fx-fr),l1_change=rel,passed=err<=1e-5+.02*abs(fx-fr) and rel<=.05))
    pd.DataFrame(rows).to_csv(ROOT/f'logs/ig_{q}_{cat}.csv',index=False)
def lockig():
    z=pd.concat([pd.read_csv(ROOT/f'logs/ig_{q}_{c}.csv') for q,c,e in spec('dev')],ignore_index=True)
    z.to_csv(ROOT/'tables/ig_dev.csv',index=False);out={}
    for g,part in z.groupby(z.category.eq('two')):
        rates=part.groupby('n').passed.mean();good=rates[rates>=.95]
        out['two' if g else 'single']=dict(n=int(good.index.min()) if len(good) else 128,qualified=bool(len(good)),dev_pass_rates={str(i):v for i,v in rates.items()})
    dump(ROOT/'locks/ig.json',out)
def coalition(op,x,r,q,which,mult=1):
    seed=58213 if which=='temporal_owen' else 58214
    game=published.Valuation(op,x,r,tuple(op.fn.events));state=np.random.get_state()
    try:
        np.random.seed(np.random.SeedSequence([seed,int(q)]).generate_state(1)[0])
        if which=='temporal_owen':return published.run_temporal(game,q,mult)
        return published.shap.KernelExplainer(game.value,r[None],link='identity').shap_values(x[None],silent=True,l1_reg=False,nsamples=mult*(2*len(x)+64))[0]
    finally:np.random.set_state(state)
def select(split,s,item):
    q,c,ev=item;p=folder(split,s,q,c);p.mkdir(parents=True,exist_ok=True)
    if (p/'seal.json').is_file():return
    if split=='test':assert (ROOT/'locks/release.json').exists()
    tic=time.perf_counter();fn=get_fn(s,q,ev);build=time.perf_counter()-tic
    x,r=arr(fn.x),arr(fn.ref);op=Oracle(fn);dx=x-r;v={};cost=[]
    n=read(ROOT/'locks/ig.json')['two' if c=='two' else 'single']['n']
    funcs={'gradinput':lambda:op.grad(x)[0]*dx,'midpoint':lambda:op.grad((x+r)/2)[0]*dx,'ig':lambda:ig(op,x,r,n),'ablation':lambda:sole(op,x,r),'temporal_owen':lambda:coalition(op,x,r,q,'temporal_owen'),'kernelshap':lambda:coalition(op,x,r,q,'kernelshap'),'agop':lambda:agop.score(op,x,r,q,s,'agop_secant')}
    published.author_components();agop.geometry(s)
    for m in METHODS:
        before=op.counts();t=time.perf_counter();v[m]=funcs[m]()
        cost.append(dict(method=m,seconds=time.perf_counter()-t,**dict(zip(['forward_rows','forward_batches','backwards','backward_rows'],op.counts()-before))))
        assert v[m].shape==x.shape and np.isfinite(v[m]).all(),(q,c,m)
    convergence=[]
    if split=='dev' and s==11 and q==min(row[0] for row in spec('dev')) and c in ['direct','long','two']:
        for m in ['temporal_owen','kernelshap']:
            vv=coalition(op,x,r,q,m,2)
            convergence.append(dict(method=m,l1_relative=np.abs(vv-v[m]).sum()/max(.001,np.abs(vv).sum()),top16_overlap=len(set(ordered(vv)[:16])&set(ordered(v[m])[:16]))/16))
    rank={m:ordered(vv).tolist() for m,vv in v.items()}
    np.savez_compressed(p/'scores.npz',**v,x=x,ref=r,events=ev)
    dump(p/'rankings.json',rank);pd.DataFrame(cost).to_csv(p/'cost.csv',index=False)
    dump(p/'seal.json',dict(scores=sha(p/'scores.npz'),rankings=sha(p/'rankings.json'),query=q,category=c,events=ev,seed=s,ig=n,build_s=build,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,convergence=convergence))
def barrier(split,seeds):
    files=[folder(split,s,q,c)/'seal.json' for s in seeds for q,c,e in spec(split)]
    assert all(p.exists() for p in files)
    dump(ROOT/f'locks/{split}_selections.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
def cor(a,b):
    return spearmanr(a,b).statistic if np.ptp(a) and np.ptp(b) else np.nan
def evaluate(split,s,item):
    q,c,ev=item;p=folder(split,s,q,c)
    assert (ROOT/f'locks/{split}_selections.json').is_file()
    if (p/'assessment.json').exists():return
    seal=read(p/'seal.json');assert sha(p/'scores.npz')==seal['scores'] and sha(p/'rankings.json')==seal['rankings']
    fn=get_fn(s,q,ev);op=Oracle(fn);rank=read(p/'rankings.json')
    with np.load(p/'scores.npz') as z:v={m:z[m] for m in METHODS};x=z['x'];r=z['ref']
    d=len(x);dx=x-r;tic=time.perf_counter()
    # Independent interventions after all final feature selections have been sealed.
    fx,fr=op.val([x,r]);y=sole(op,x,r);material=abs(y)>=max(1e-7,.01*np.max(abs(y)))
    true_rank=ordered(y);sparse=[];rows=[];groups={tuple(sorted(ids[:k])) for ids in rank.values() for k in KS}
    masks=sorted(groups);xs=[]
    for key in masks:
        j=list(key);drop=x.copy();keep=r.copy();drop[j]=r[j];keep[j]=x[j];xs.extend([drop,keep])
    response=op.val(xs).reshape(-1,2);lookup=dict(zip(masks,response))
    for m,a in v.items():
        error=a-y
        rows.append(dict(method=m,mae=abs(error).mean(),relative_mae=abs(error).sum()/max(1e-12,abs(y).sum()),signed_rho=cor(a,y),magnitude_rho=cor(abs(a),abs(y)),sign_agree=np.mean(np.sign(a[material])==np.sign(y[material])) if material.any() else np.nan,n_material=material.sum(),overlap=len(set(rank[m][:16])&set(true_rank[:16]))/16,mean_abs_effect=abs(y).mean(),max_abs_effect=abs(y).max(),reference_norm=np.linalg.norm(dx),sum_residual=abs(a.sum()-(fx-fr)),sum_tol=1e-5+.02*abs(fx-fr)))
        for k in KS:
            ix=rank[m][:k];drop,keep=lookup[tuple(sorted(ix))];effect=fx-drop;pred=a[ix].sum()
            sparse.append(dict(method=m,k=k,comp=abs(effect),suff=abs(fx-keep),signed_drop=effect,signed_pred=pred,sign_correct=float(np.sign(effect)==np.sign(pred)) if abs(effect)>1e-7 else np.nan,drop_norm=np.linalg.norm(dx[ix]),drop_logit=drop,keep_logit=keep))
    active=np.flatnonzero(dx!=0);rng=np.random.default_rng([7079,q,*ev])
    eligible=list(itertools.combinations(active,2));ix=rng.choice(len(eligible),min(12,len(eligible)),replace=False)
    pairs=np.array([eligible[j] for j in ix],dtype=int).reshape(-1,2)
    xp=np.tile(x,(len(pairs),1))
    for j,(a,b) in enumerate(pairs):xp[j,[a,b]]=r[[a,b]]
    fpair=op.val(xp) if len(xp) else np.array([])
    inter=y[pairs[:,0]]+y[pairs[:,1]]-(fx-fpair)
    pool=active[np.argsort(abs(dx[active]),kind='stable')]
    sample=pool[np.linspace(0,len(pool)-1,min(8,len(pool)),dtype=int)]
    doses=np.array([.01,.1,.5,1.]);xx=[x-np.eye(1,d,j).ravel()*dx[j]*t for j in sample for t in doses]
    cy=(fx-op.val(xx)).reshape(-1,len(doses))
    gm=op.grad(x,memory=True,readout=False)[0];gd=op.grad(x,memory=False,readout=True)[0];gg=op.grad(x)[0]
    patherr=np.max(abs(gm+gd-gg))
    assert patherr<1e-8 and np.max(abs(y-v['ablation']))<1e-9,(q,c,patherr)
    np.savez_compressed(p/'effects.npz',singleton=y,group_mask=np.array([np.isin(np.arange(d),key) for key in masks]),group_logits=response,original=fx,reference=fr,pairs=pairs,pair_drop=fpair,interactions=inter,dose_features=sample,doses=doses,dose_response=cy,observed_grad=gg,memory_grad=gm,readout_grad=gd)
    pd.DataFrame(rows).to_csv(p/'metrics.csv',index=False);pd.DataFrame(sparse).to_csv(p/'sparse.csv',index=False)
    dump(p/'assessment.json',dict(path_error=patherr,max_ablation_error=max(abs(y-v['ablation'])),seconds=time.perf_counter()-tic,counts=op.counts().tolist(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
