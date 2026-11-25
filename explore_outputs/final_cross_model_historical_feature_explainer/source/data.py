from pathlib import Path
import hashlib,json,os
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
Q=Path(os.environ.get('XMODEL_QIEA','/home/chenruizhang/.paseo/worktrees/operation-aware-results-clean/QIEA-TGX'))
MODEL=Q/'TGNNmodels/xgraph/models'
DATA=MODEL/'ext/tgat/processed'
def dump(path,v):
    def conv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x))
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(v,default=conv,indent=1)+'\n')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for a in iter(lambda:f.read(1<<20),b''):h.update(a)
    return h.hexdigest()
def preprocess():
    src=ROOT/'assets/CollegeMsg.txt.gz'
    raw=pd.read_csv(src,sep=r'\s+',header=None)
    assert raw.shape==(59835,3)
    raw.columns=['u','i','unix'];raw['raw_id']=np.arange(1,len(raw)+1)
    df=raw.sort_values(['unix','raw_id']).copy();df['ts']=df.unix-df.unix.min();df['e_idx']=df.raw_id
    n=int(df[['u','i']].max().max()+1)
    sent=np.zeros(n);received=np.zeros(n);last_s=np.full(n,np.nan);last_r=last_s.copy();pairs={}
    feat=np.zeros((len(df)+1,8))
    # Strictly earlier timestamps only; no feature in a tie group observes another message in the group.
    times=df.ts.to_numpy();uall=df.u.to_numpy();vall=df.i.to_numpy();ids=df.e_idx.to_numpy()
    cuts=np.r_[0,np.flatnonzero(np.diff(times))+1,len(df)]
    for a,b in zip(cuts[:-1],cuts[1:]):
        t=times[a]
        for i in range(a,b):
            u,v=uall[i],vall[i];feat[ids[i]]=np.log1p([sent[u],received[v],received[u],sent[v],pairs.get((u,v),0),t-last_s[u] if np.isfinite(last_s[u]) else 0,t-last_r[v] if np.isfinite(last_r[v]) else 0,pairs.get((v,u),0)])
        for i in range(a,b):
            u,v=uall[i],vall[i];sent[u]+=1;received[v]+=1;last_s[u]=last_r[v]=t;pairs[u,v]=pairs.get((u,v),0)+1
    train=ids[times<=np.quantile(times,.7)];mean=feat[train].mean(0);std=feat[train].std(0);feat[1:]=(feat[1:]-mean)/std
    np.save(ROOT/'assets/uci.npy',feat);df.to_csv(ROOT/'assets/uci.csv',index=False);dump(ROOT/'configs/uci_standardization.json',dict(mean=mean,std=std,raw_sha256=sha(src),input_fields=list(raw.columns[:3])))
def load(ds):
    if ds=='uci':
        df=pd.read_csv(ROOT/'assets/uci.csv');x=np.load(ROOT/'assets/uci.npy',mmap_mode='r');n=np.zeros((int(df[['u','i']].max().max())+1,8))
    else:
        name='wikipedia' if ds=='wiki' else ds
        df=pd.read_csv(DATA/f'ml_{name}.csv');x=np.load(DATA/f'ml_{name}.npy',mmap_mode='r');n=np.load(DATA/f'ml_{name}_node.npy',mmap_mode='r')
    return df,x,n
if __name__=='__main__':
    preprocess()
    meta={}
    for ds in ('wiki','reddit','uci'):
        d,x,n=load(ds);ts=d.ts.to_numpy();cuts=np.quantile(ts,[.7,.85]);meta[ds]=dict(events=len(d),nodes=len(set(d.u)|set(d.i)),features=x.shape[1],splits=[int((ts<=cuts[0]).sum()),int(((ts>cuts[0])&(ts<=cuts[1])).sum()),int((ts>cuts[1]).sum())],cut_times=cuts,time_range=[ts.min(),ts.max()],node_rows=len(n))
    dump(ROOT/'configs/datasets.json',meta)
