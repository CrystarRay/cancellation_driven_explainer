"""Exact, bounded four-coordinate Owen reference on the first registered development link."""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from model_data import load_context
from run import Calls, perm_owen

ROOT=Path(__file__).resolve().parents[1]

def main():
    q=int(pd.read_csv(ROOT/'cohort.csv').query('split=="dev"').sort_values('batch').iloc[0]['query'])
    rows=[]
    for seed in [11,29,47]:
        fn=load_context(seed,q,2);oracle=Calls(fn)
        x=fn.x.numpy();ref=fn.ref.numpy()
        groups=[block*172+np.lexsort((np.arange(172),-abs(x-ref)[block*172:(block+1)*172]))[:2] for block in (0,1)]
        coords=np.concatenate(groups)
        # Other coordinates remain at their observed values in every coalition.
        anchor=x.copy();anchor[coords]=ref[coords]
        bits=((np.arange(16)[:,None]>>np.arange(4))&1).astype(bool)
        settings=np.tile(anchor,(16,1));settings[:,coords]=np.where(bits,x[coords],ref[coords])
        f=oracle.val(settings)
        sums=np.zeros(4)
        for order in [(0,1),(1,0)]:
            for p in permutations((0,1)):
                for r in permutations((0,1)):
                    coalition=0
                    for j in [2*order[0]+i for i in p]+[2*order[1]+i for i in r]:
                        expanded=coalition|(1<<j)
                        sums[j]+=(f[expanded]-f[coalition])/8
                        coalition=expanded
        approx,half=perm_owen(oracle,x,anchor,q)
        assert np.allclose(approx.reshape(2,172).sum(1),sums.reshape(2,2).sum(1),atol=1e-11)
        assert abs(sums.sum()-f[-1]+f[0])<1e-12
        for j,idx in enumerate(coords):
            rows.append(dict(seed=seed,query=q,event=fn.events[idx//172],coordinate=int(idx%172),
                             exact=sums[j],owen4=approx[idx],absolute_error=abs(sums[j]-approx[idx]),half_difference=half[idx],
                             restricted_contrast=f[-1]-f[0],validation_forward_rows=oracle.forwards))
    result=pd.DataFrame(rows)
    result.to_csv(ROOT/'audit/restricted_owen_reference.csv',index=False)
    print(result.groupby('seed').absolute_error.agg(['mean','max']))
if __name__=='__main__':main()
