"""Signed AGOP feature-attribution methods on native, fixed-event raw-feature oracles."""
from functools import lru_cache
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FEX3=ROOT.parent/'autonomous_tgn_feature_explainer_fex3'
GEOMETRY=ROOT.parent/'tgn_feature_discovery_fex2/raw'
NFEATURES=172
RIDGE=1e-6

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

@lru_cache(maxsize=3)
def geometry(seed):
    with np.load(GEOMETRY/f'seed{seed}/geometry.npz') as saved:
        gram=saved['agop_matrix']
        basis=saved['agop_basis'][:,:16]
    gram=gram*(NFEATURES/np.trace(gram))+RIDGE*np.eye(NFEATURES)
    if np.linalg.cholesky(gram).shape!=(NFEATURES,NFEATURES):
        raise ArithmeticError('Invalid feature geometry')
    return gram,basis

def corner_totals(oracle,x,ref):
    if len(x)==NFEATURES:
        reference,observed=oracle.val(np.stack([ref,x]))
        return np.array([observed-reference])
    if len(x)!=2*NFEATURES:raise ValueError('Expected one or two historical event rows.')
    a,b=NFEATURES,2*NFEATURES
    reference,observed,first,second=oracle.val(np.stack([ref,x,np.r_[x[:a],ref[a:b]],np.r_[ref[:a],x[a:b]]]))
    return .5*np.array([first-reference+observed-second,second-reference+observed-first])

def reconcile(midpoint_scores,delta,totals,gram):
    """Conditional slope correction given each event's signed full-feature contrast."""
    delta=np.asarray(delta).reshape(-1,NFEATURES)
    before=np.asarray(midpoint_scores).reshape(delta.shape)
    weighted=delta@gram
    leverage=delta*weighted
    denom=leverage.sum(axis=1)
    active=np.any(delta!=0,axis=1)
    if np.any(denom[active]<=0):
        raise ArithmeticError('Nonpositive secant denominator')
    residual=np.asarray(totals)-before.sum(axis=1)
    step=np.divide(residual,denom,out=np.zeros_like(residual),where=active)
    result=before+step[:,None]*leverage
    if not np.all(np.isfinite(result)) or np.max(abs(result.sum(axis=1)-totals))>1e-9:
        raise ArithmeticError('Feature contributions failed the event-sum qualification')
    return result.ravel()

def score(oracle,x,ref,query,seed,method):
    """Return signed, unaggregated contributions in oracle event-major raw coordinates."""
    x=np.asarray(x,dtype=float).ravel();ref=np.asarray(ref,dtype=float).ravel()
    if x.shape!=ref.shape or x.size not in (NFEATURES,2*NFEATURES):raise ValueError('Input/reference shape mismatch.')
    delta=x-ref
    gram,basis=geometry(seed)
    if method=='agop16':
        g=oracle.grad(x)[0].reshape(-1,NFEATURES)
        return ((g@basis)@basis.T).ravel()*delta
    if method=='agop_secant':
        midpoint=oracle.grad((x+ref)/2)[0]*delta
        return reconcile(midpoint,delta,corner_totals(oracle,x,ref),gram)
    raise ValueError(f'Unknown AGOP explainer: {method}')

def score_with_cost(oracle,x,ref,query,seed,method):
    t=time.perf_counter();before=oracle.counts()
    values=score(oracle,x,ref,query,seed,method)
    after=oracle.counts()-before
    return values,dict(seconds=time.perf_counter()-t,forward_rows=int(after[0]),reverse_calls=int(after[1]),reverse_rows=int(after[2]))

def inference(query,seed,method,k,fresh=False,level=2):
    sys.path.insert(0,str(FEX3/'source'))
    from explain_native import context
    from run import Calls,rank
    if not 1<=k<=level*NFEATURES:raise ValueError('k exceeds the available event-feature cells.')
    tick=time.perf_counter()
    fn,meta,cached=context(query,seed,level,fresh);seconds=time.perf_counter()-tick
    x=fn.x.numpy();ref=fn.ref.numpy()
    vals,profile=score_with_cost(Calls(fn),x,ref,query,seed,method)
    selected=[dict(event=int(fn.events[j//NFEATURES]),coordinate=int(j%NFEATURES),observed=float(x[j]),
                   reference=float(ref[j]),score=float(vals[j])) for j in rank(vals)[:k]]
    return dict(query=query,seed=seed,checkpoint_step=1985,method=method,**meta,cached_context=cached,context_seconds=seconds,
                attribution_cost=profile,events=[dict(event=int(e),scores=row.tolist(),score_sum=float(row.sum()))
                for e,row in zip(fn.events,vals.reshape(-1,NFEATURES))],selected=selected)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('query',type=int);p.add_argument('--seed',choices=[11,29,47],type=int,default=11)
    p.add_argument('--method',choices=['agop16','agop_secant'],default='agop_secant')
    p.add_argument('--level',choices=[1,2],type=int,default=2);p.add_argument('--k',type=int,default=8)
    p.add_argument('--fresh',action='store_true')
    args=p.parse_args()
    print(json.dumps(inference(args.query,args.seed,args.method,args.k,args.fresh,args.level),indent=2,allow_nan=False))
