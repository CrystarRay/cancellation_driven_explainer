import time
import numpy as np
from run import rank

def corrected_midpoint(oracle,x,ref):
    d=x-ref
    level=len(x)//172
    h=oracle.grad((x+ref)/2)[0]
    rows=[ref,x]
    if level==2:
        rows.extend([np.r_[x[:172],ref[172:]],np.r_[ref[:172],x[172:]]])
    vals=oracle.val(rows)
    if level==1:total=np.array([vals[1]-vals[0]])
    elif level==2:
        r,y,a,b=vals
        total=.5*np.array([a-r+y-b,b-r+y-a])
    else:raise ValueError(level)
    most=(d*h).reshape(level,172)
    sq=d.reshape(level,172)**2
    correction=(total-most.sum(axis=1))/np.where(sq.sum(axis=1)>0,sq.sum(axis=1),1)
    out=most+sq*correction[:,None]
    assert np.max(abs(out.sum(1)-total))<1e-9 and np.isfinite(out).all()
    return out.ravel()

def candidate(oracle,x,ref,query,seed,level,phase,state,base):
    t=time.perf_counter();c=oracle.counts()
    if phase=='v1':
        a=corrected_midpoint(oracle,x,ref)
    else:raise ValueError(phase)
    return {phase:a},{phase:[time.perf_counter()-t,*(oracle.counts()-c)]},{},{phase:rank(a)}
