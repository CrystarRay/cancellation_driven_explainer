"""Locked group-effect estimates and independent full-path group interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch
from numpy.polynomial.legendre import leggauss

from workload import ROOT, EXP, METHODS, digest, dump, panels
sys.path.append(str(EXP/'tgn_feature_explainer_fex4/source'))
import agop
import published
from native_h1 import get_context

class Oracle:
    def __init__(self, fn, columns, memo=True, batch=12):
        self.fn=fn
        self.columns=np.asarray(columns)
        self.x=fn.x.detach().numpy().copy()
        self.r=self.x.copy()
        self.r[self.columns]=fn.ref.detach().numpy()[self.columns]
        self.memo=memo
        self.batch=batch
        self.cache={}
        self.binary=set()
        self.requests=self.rows=self.forward_batches=self.backwards=self.grad_rows=0

    def val(self, x):
        x=np.ascontiguousarray(np.atleast_2d(x),dtype=np.float64)
        self.requests+=len(x)
        changing=self.x[self.columns]!=self.r[self.columns]
        for v in x[:,self.columns]:
            assert np.all((v==self.r[self.columns])|(v==self.x[self.columns]))
            # A zero-distance coordinate is indistinguishable in a native coalition evaluation.
            self.binary.add(int(((v==self.r[self.columns])*changing)@(1<<np.arange(len(changing)))))
        if self.memo:
            keys=[v.tobytes() for v in x]
            new=list(dict.fromkeys(k for k in keys if k not in self.cache))
            if new:
                values=np.stack([np.frombuffer(k,dtype=float) for k in new])
                self.cache.update(zip(new,self.forward(values)))
            return np.array([self.cache[k] for k in keys])
        return self.forward(x)

    def forward(self, x):
        result=[]
        with torch.no_grad():
            for v in torch.tensor(x,dtype=torch.float64).split(self.batch):
                result.extend(self.fn(v).numpy().tolist())
                self.rows+=len(v)
                self.forward_batches+=1
        return np.asarray(result)

    def grad(self, x):
        x=np.array(np.atleast_2d(x),dtype=np.float64)
        self.requests+=len(x)
        result=[]
        for v in torch.from_numpy(x).split(4):
            v=v.detach().requires_grad_(True)
            g=torch.autograd.grad(self.fn(v).sum(),v)[0]
            result.append(g.detach().numpy())
            self.rows+=len(v);self.grad_rows+=len(v)
            self.forward_batches+=1;self.backwards+=1
        return np.concatenate(result)

def author_score(op,p):
    val=published.Valuation(op,op.x,op.r,p['events'])
    funcs,wrapper,code=published.author_components()
    class Cap(wrapper):
        def __call__(self,X,**kwargs):
            return super().__call__(X,nsamples=32,**kwargs)
    ns={**funcs,'KernelExplainerWithNsamples':Cap}
    exec(code,ns)
    sg=published.SimpleNamespace(get_events=lambda:val.events)
    refs={e:torch.from_numpy(np.r_[1.,1.,row]) for e,row in zip(val.events,op.r.reshape(-1,172))}
    scores=[]
    for i,e in enumerate(val.events):
        np.random.seed(np.random.SeedSequence([58213,p['query'],i]).generate_state(1)[0])
        a=ns['explain_event_monte_carlo'](val,0,0,1.,int(e),sg,sg,refs,True,550).values[0]
        assert np.all(a[:2]==0)
        scores.extend(a[2:])
    return np.asarray(scores)

def shap_score(op,p):
    np.random.seed(np.random.SeedSequence([58214,p['query']]).generate_state(1)[0])
    return published.shap.KernelExplainer(op.val,op.r[None],link='identity').shap_values(
        op.x[None],nsamples=64,silent=True,l1_reg=False)[0]

def attributes(name,op,p,seed,n=16):
    x,r=op.x,op.r
    dx=x-r
    if name=='observed':return op.grad(x)[0]*dx
    if name=='midpoint':return op.grad((x+r)/2)[0]*dx
    if name=='ig':
        nodes,weights=leggauss(n)
        return (.5*weights@op.grad(r+(nodes[:,None]+1)*.5*dx))*dx
    if name=='agop':return agop.score(op,x,r,p['query'],seed,'agop_secant')
    if name=='owen':return author_score(op,p)
    if name=='kernelshap':return shap_score(op,p)
    if name=='singletons':
        v=np.tile(x,(len(op.columns)+1,1))
        v[np.arange(1,len(v)),op.columns]=r[op.columns]
        logits=op.val(v);z=np.zeros_like(dx)
        z[op.columns]=logits[0]-logits[1:]
        return z
    raise ValueError(name)

def folder(p,s):
    return ROOT/'runs'/p['split']/str(p['query'])/f'seed{s}'/p['panel']

def masks_and_values(p,op):
    ids=np.array([r['mask'] for r in p['groups']])
    bits=((ids[:,None]>>np.arange(16))&1).astype(bool)
    x=np.tile(op.x,(len(ids),1))
    x[:,op.columns]=np.where(bits,op.r[op.columns],op.x[op.columns])
    return ids,bits,x

def stats(op):
    return dict(requests=op.requests,forward_rows=op.rows,forward_batches=op.forward_batches,
                backwards=op.backwards,gradient_rows=op.grad_rows)

def select(p,seed):
    dest=folder(p,seed);dest.mkdir(exist_ok=True,parents=True)
    if (dest/'seal.json').exists():return
    start=time.perf_counter()
    fn=get_context(seed,p['query'],p['events'])
    setup=time.perf_counter()-start
    learned={};timings=[];used=set();visits={};quad={}
    for m in METHODS:
        op=Oracle(fn,p['columns'])
        t=time.perf_counter()
        out=attributes(m,op,p,seed)
        duration=time.perf_counter()-t
        assert np.isfinite(out).all()
        learned[m]=out[op.columns]
        timings.append(dict(method=m,seconds=duration,**stats(op)))
        used.update(op.binary);visits[m]=sorted(op.binary)
        if m=='ig' and p['split']=='dev':
            finer=attributes(m,op,p,seed,32)[op.columns]
            quad['doubling_l1']=np.linalg.norm(finer-learned[m],ord=1)/max(1e-6,np.linalg.norm(finer,ord=1))
    ids,bits,_=masks_and_values(p,op)
    active=(op.x[op.columns]!=op.r[op.columns])@(1<<np.arange(16))
    novel=np.array([int(i)&int(active) not in used for i in ids])
    sizes=bits.sum(1)
    pred={m:bits@v for m,v in learned.items()}
    selections={}
    for k in (2,4,8):
        pool=np.where((sizes==k)&novel)[0]
        if not len(pool):continue
        rng=np.random.default_rng([1183,p['query'],*p['events'],k])
        rand=rng.choice(pool,min(4,len(pool)),replace=False)
        sel={m:int(pool[np.argmax(abs(v[pool]))]) for m,v in pred.items()}
        sel.update(random=int(rand[0]),random_search_extra=list(map(int,rand)))
        selections[k]=sel
    np.savez_compressed(dest/'predictions.npz',ids=ids,novel=novel,bits=bits,x=op.x[op.columns],
        ref=op.r[op.columns],**pred,**{m+'_credit':v for m,v in learned.items()})
    dump(dest/'selections.json',selections);dump(dest/'calibration_masks.json',visits)
    pd.DataFrame(timings).to_csv(dest/'attribution_cost.csv',index=False)
    dump(dest/'seal.json',dict(query=p['query'],seed=seed,panel=p['panel'],quad=quad,
        build=setup,updates=int(fn.n_updates),commits=int(fn.n_commits),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        hashes={f:digest(dest/f) for f in ('predictions.npz','selections.json','calibration_masks.json','attribution_cost.csv')}))

def evaluate(p,seed):
    dest=folder(p,seed)
    if (dest/'exact.npz').is_file():return
    check=json.loads((ROOT/'locks'/f"{p['split']}_seals.json").read_text())
    seal=dest/'seal.json'
    assert check[str(seal.relative_to(ROOT))]==digest(seal)
    for f,h in json.loads(seal.read_text())['hashes'].items():assert digest(dest/f)==h
    t=time.perf_counter();fn=get_context(seed,p['query'],p['events']);setup=time.perf_counter()-t
    op=Oracle(fn,p['columns'],memo=False,batch=12)
    ids,bits,x=masks_and_values(p,op)
    t=time.perf_counter();fx=op.forward(op.x[None])[0];logits=op.forward(x)
    batched=time.perf_counter()-t;exact_stats=stats(op)
    assert abs(fx-fn.native)<1e-8
    serial=Oracle(fn,p['columns'],memo=False,batch=1)
    t=time.perf_counter();fs=serial.forward(serial.x[None])[0];ys=serial.forward(x)
    elapsed=time.perf_counter()-t
    err=max(abs(fs-fx),np.max(abs(ys-logits)))
    assert err<1e-8,(seed,p['query'],err)
    chosen=json.loads((dest/'selections.json').read_text())
    nominated=set()
    for results in chosen.values():
        for v in results.values():nominated.update(v if isinstance(v,list) else [v])
    idx=np.array(sorted(nominated),dtype=int)
    fresh=op.forward(x[idx]) if len(idx) else np.array([])
    assert np.allclose(fresh,logits[idx],rtol=0,atol=1e-8)
    y=fx-logits
    ref_logit=op.forward(op.r[None])[0]
    saved=np.load(dest/'predictions.npz')
    ig_tol=1e-5+.02*abs(fx-ref_logit)
    dump(dest/'cost.json',dict(batched=batched,serial=elapsed,setup=setup,serial_parity=err,
           fresh_nominations=len(idx),ig_residual=abs(saved['ig_credit'].sum()-(fx-ref_logit)),ig_tolerance=ig_tol,
           rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**exact_stats))
    np.savez_compressed(dest/'exact.npz',ids=ids,factual=fx,reference=ref_logit,logits=logits,effects=y,
                        serial_logits=ys,verified_indices=idx,verified_logits=fresh)

def run_item(job):
    stage,p,seed=job
    (select if stage=='select' else evaluate)(p,seed)
    return p['query'],p['panel'],seed

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['select','seal','evaluate']);parser.add_argument('split')
    a=parser.parse_args();torch.set_num_threads(1)
    ps=panels(a.split);seeds=[11] if a.split=='dev' else [11,29,47]
    jobs=[(a.stage,p,s) for s in seeds for p in ps]
    if a.split=='test':assert (ROOT/'locks/release.json').is_file()
    if a.stage=='seal':
        files=[folder(p,s)/'seal.json' for _,p,s in jobs]
        dump(ROOT/'locks'/f'{a.split}_seals.json',{str(f.relative_to(ROOT)):digest(f) for f in files})
        return
    with ProcessPoolExecutor(max_workers=min(len(jobs),int(os.environ.get('H1_WORKERS',8)))) as pool:
        for v in pool.map(run_item,jobs):print(a.stage,v,flush=True)
if __name__=='__main__':main()
