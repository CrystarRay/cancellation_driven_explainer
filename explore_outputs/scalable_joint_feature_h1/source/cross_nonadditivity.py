"""Resolve observed cross-group residuals into within-event and between-event terms."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch

from native_h1 import get_context
from workload import ROOT, panels

@torch.no_grad()
def evaluate(job):
    p,s=job
    dest=ROOT/'runs'/p['split']/str(p['query'])/f'seed{s}'/p['panel']
    z=np.load(dest/'predictions.npz');e=np.load(dest/'exact.npz')
    b=z['bits'];cross=np.flatnonzero(b[:,:8].any(1)&b[:,8:].any(1))
    parts=[]
    for j,event in enumerate(p['events']):
        fn=get_context(s,p['query'],(event,))
        masks,ix=np.unique(b[cross,j*8:(j+1)*8],axis=0,return_inverse=True)
        cols=np.array(p['columns'][j*8:(j+1)*8])%172
        x=np.tile(fn.x.numpy(),(len(masks),1))
        x[:,cols]=np.where(masks,fn.ref.numpy()[cols],fn.x.numpy()[cols])
        logits=np.concatenate([fn(v).numpy() for v in torch.from_numpy(x).split(12)])
        parts.append(fn.native-logits[ix])
    y=e['effects'][cross];between=parts[0]+parts[1]-y;within=z['singletons'][cross]-(parts[0]+parts[1])
    assert np.allclose(between+within,z['singletons'][cross]-y,atol=1e-12,rtol=0)
    return pd.DataFrame(dict(query=p['query'],seed=s,panel=p['panel'],mask=z['ids'][cross],novel=z['novel'][cross],
            size=b[cross].sum(1),exact=y,delta_first=parts[0],delta_second=parts[1],between=between,within=within,
            material_between=abs(between)>np.maximum(1e-6,.1*np.maximum(abs(y),abs(parts[0])+abs(parts[1])))))
if __name__=='__main__':
    split=sys.argv[1];torch.set_num_threads(1)
    jobs=[(p,s) for p in panels(split) for s in ([11] if split=='dev' else [11,29,47])]
    with ProcessPoolExecutor(max_workers=min(6,len(jobs))) as pool:
        pd.concat(pool.map(evaluate,jobs),ignore_index=True).to_csv(ROOT/'tables'/f'{split}_cross_components.csv',index=False)
