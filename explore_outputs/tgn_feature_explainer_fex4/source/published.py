"""TGNNSHAP's pinned feature solver on the frozen raw-feature oracle; flat KernelSHAP."""
from __future__ import annotations
import ast
import hashlib
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Union

import numpy as np
import pandas as pd
import torch

CACHE=Path(os.environ.get('FEX4_PUBLISHED_CACHE',Path.home()/'.cache/fex4_published_solver'))
sys.path.insert(0,str(CACHE/'deps'))
import shap

HASH='b2abffd90fa8dd52be2d26f7211f80b5a0e44243da60715fa8b2837d77f1ed89'
OUTER_SAMPLES=550
FEATURES=172

@lru_cache(maxsize=1)
def author_components():
    """Load exact upstream function nodes without initializing its unrelated DyGLib/CUDA stack."""
    if shap.__version__!='0.47.2':
        raise RuntimeError('The pinned author solver requires SHAP 0.47.2; run setup_published.sh')
    source=(CACHE/'author_explainer.py').read_bytes()
    if hashlib.sha256(source).hexdigest()!=HASH:raise RuntimeError('Unexpected TGNNSHAP upstream source')
    tree=ast.parse(source)
    author_wrapper=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='KernelExplainerWithNsamples')
    author_class=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ShapleyExplainerFeatures')
    func=next(n for n in author_class.body if isinstance(n,ast.FunctionDef) and n.name=='explain_event_monte_carlo')
    base_globals=dict(shap=shap,pd=pd,np=np,torch=torch,Union=Union,CONFIG=SimpleNamespace(model=SimpleNamespace(task='logit')))
    exec(compile(ast.Module(body=[author_wrapper],type_ignores=[]),'pinned_tgnnshap_wrapper','exec'),base_globals)
    return base_globals,base_globals['KernelExplainerWithNsamples'],compile(ast.Module(body=[func],type_ignores=[]),'pinned_tgnnshap_feature_solver','exec')

class Valuation:
    def __init__(self,oracle,x,ref,events):
        self.oracle=oracle; self.x=x; self.ref=ref; self.events=np.array(events)
        self.rows=0
        self.event_features=dict(zip(events,x.reshape(-1,FEATURES)))
        self.neighbor_finder=SimpleNamespace(get_edge_features=lambda ids:torch.from_numpy(np.stack([self.event_features[i] for i in ids])))
        self.data=SimpleNamespace(node_interact_times={e:1.0 for e in events})
        self._get_labels=lambda d:['fixed_structure','fixed_time']+list(map(str,range(d)))
    def value(self,xs):
        self.rows+=len(xs)
        return np.asarray(self.oracle.val(xs)).reshape(-1)
    def get_y_ref(self,src,dst,event_ids,timestamp,k,sg_src,sg_dst,mask,imputation):
        unique,inverse=np.unique(mask!=0,axis=0,return_inverse=True)
        xs=np.tile(self.ref,(len(unique),1))
        # event_ids arrive sorted in the upstream method; native leaves remain in receiver-role order.
        for col,event in enumerate(event_ids):
            slot=np.where(self.events==event)[0].item()
            span=slice(slot*FEATURES,(slot+1)*FEATURES)
            xs[unique[:,col],span]=self.x[span]
        return torch.from_numpy(self.value(xs)[inverse].reshape(1,k))
    def get_y(self,src,dst,timestamp,event_ids,event,k,l,sg_src,sg_dst,mask,features,imputation):
        blocks,inverse=np.unique(mask!=0,axis=0,return_inverse=True)
        slot=np.where(self.events==event)[0].item()
        out=[]
        for block in blocks:
            x=np.tile(self.ref,(l,1))
            for col,other in enumerate(event_ids):
                idx=np.where(self.events==other)[0].item()
                span=slice(idx*FEATURES,(idx+1)*FEATURES)
                if idx==slot:
                    assert block[col] and np.all(features[:,:2]==1.)
                    x[:,span]=features[:,2:]
                elif block[col]:x[:,span]=self.x[span]
            out.append(self.value(x))
        return torch.from_numpy(np.stack(out,axis=1)[:,inverse])

def run_temporal(val,query,budget_multiplier):
    funcs,wrapper,code=author_components()
    class BoundedAuthorWrapper(wrapper):
        def __call__(self,X,**kwargs):
            # Only the sample cap changes. The upstream wrapper calls shap_values(...,l1_reg=False).
            return super().__call__(X,nsamples=budget_multiplier*(2*FEATURES+64),**kwargs)
    namespace={**funcs,'KernelExplainerWithNsamples':BoundedAuthorWrapper}
    exec(code,namespace)
    sg=SimpleNamespace(get_events=lambda:val.events)
    refs={e:torch.from_numpy(np.r_[1.,1.,v]) for e,v in zip(val.events,val.ref.reshape(-1,FEATURES))}
    scores=[]
    for i,e in enumerate(val.events):
        np.random.seed(np.random.SeedSequence([58213,int(query),i]).generate_state(1)[0])
        expl=namespace['explain_event_monte_carlo'](val,0,0,1.,int(e),sg,sg,refs,True,OUTER_SAMPLES)
        if np.max(abs(expl.values[0,:2]))!=0:raise AssertionError('Fixed timing/structure acquired a score')
        scores.append(expl.values[0,2:])
    return np.concatenate(scores)

def score(oracle,x,ref,query,budget_multiplier=1):
    """Return scores, FEX3-style timings/counters and numeric diagnostics. Multiplier 2 is a sensitivity check."""
    x=np.asarray(x,dtype=float).ravel();ref=np.asarray(ref,dtype=float).ravel()
    if x.shape!=ref.shape or len(x)!=2*FEATURES or budget_multiplier not in (1,2):
        raise ValueError('Expected two 172-coordinate events and a 1x or 2x coalition budget')
    events=getattr(getattr(oracle,'fn',None),'events',(1,2))
    if len(set(events))!=2 or min(events)<=0:raise ValueError('Expected two distinct strictly historical event IDs')
    val=Valuation(oracle,x,ref,events)
    rng_state=np.random.get_state()
    try:
        author_components() # initialization is charged separately from the attribution timing
        t=time.perf_counter()
        temporal=run_temporal(val,query,budget_multiplier)
        n=val.rows; ct=time.perf_counter()-t
        np.random.seed(np.random.SeedSequence([58214,int(query)]).generate_state(1)[0])
        t=time.perf_counter()
        flat=shap.KernelExplainer(val.value,ref[None],link='identity').shap_values(
            x[None],silent=True,l1_reg=False,nsamples=budget_multiplier*(2*len(x)+64))[0]
        cf=time.perf_counter()-t
    finally:np.random.set_state(rng_state)
    scores={'temporal_owen':temporal,'kernelshap':flat}
    assert all(a.shape==x.shape and np.isfinite(a).all() for a in scores.values())
    return scores,{'temporal_owen':[ct,n,0,0],'kernelshap':[cf,val.rows-n,0,0]},{}
