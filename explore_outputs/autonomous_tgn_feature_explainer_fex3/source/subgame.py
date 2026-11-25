"""Independent exact Owen labels for a restricted game with two groups of four."""
import itertools
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from run import ROOT,Calls,rank,path_slopes,perm_owen
from model_data import load_context
from revisions import corrected_midpoint

def truth(f):
    ans=np.zeros(8)
    for j in range(8):
        event=j//4;peers=[i for i in range(event*4,event*4+4) if i!=j]
        other=240 if event==0 else 15
        for k in range(4):
            for s in itertools.combinations(peers,k):
                mask=sum(1<<i for i in s)
                for before in [0,other]:
                    z=mask|before
                    ans[j]+=(f[z|1<<j]-f[z])/(8*math.comb(3,k))
    assert abs(ans.sum()-(f[-1]-f[0]))<1e-9
    return ans

def main(split,seed):
    roster=pd.read_csv(ROOT/'cohort.csv');rows=[]
    for q in roster.query('split==@split').sort_values('batch')['query'].iloc[:4]:
        fn=load_context(seed,q,2);op=Calls(fn);x=fn.x.numpy().ravel();origin=fn.ref.numpy().ravel()
        rng=np.random.default_rng([57109,int(q)]);ids=[]
        for e in range(2):
            d=x[172*e:172*(e+1)]-origin[172*e:172*(e+1)]
            r=rank(d);rest=r[2:][d[r[2:]]!=0];ids+=list(172*e+np.r_[r[:2],rng.choice(rest,2,replace=False)])
        ref=x.copy();ref[ids]=origin[ids];dx=x-ref
        # Scores are computed before reading the enumerated coalition labels.
        scores={'gradinput':op.grad(x)[0]*dx,'midpoint':op.grad((ref+x)/2)[0]*dx,'ig16':path_slopes(op,ref,x,16)*dx,'owen4':perm_owen(op,x,ref,q)[0]}
        if split=='dev' or __import__('json').loads((ROOT/'candidate_lock.json').read_text())['selected']=='v1':
            scores['v1']=corrected_midpoint(op,x,ref)
        ab=np.tile(x,(9,1));ab[np.arange(8),ids]=ref[ids];v=op.val(ab)
        scores['ablation']=np.zeros_like(x);scores['ablation'][ids]=v[-1]-v[:-1]
        masks=(np.arange(256)[:,None]>>np.arange(8))&1
        states=np.tile(ref,(256,1));states[:,ids]+=masks*dx[ids]
        table=op.val(states);exact=truth(table)
        path=ROOT/'subgames'/split/f'seed{seed}';path.mkdir(parents=True,exist_ok=True)
        np.savez(path/f'q{q}.npz',ids=ids,coalition_logits=table,exact=exact,**{k:z[ids] for k,z in scores.items()})
        for m,z in scores.items():
            a=z[ids];rows.append(dict(query=q,seed=seed,method=m,mae=np.mean(abs(a-exact)),max_error=max(abs(a-exact)),spearman=spearmanr(a,exact).statistic))
    pd.DataFrame(rows).to_csv(path/'metrics.csv',index=False)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
