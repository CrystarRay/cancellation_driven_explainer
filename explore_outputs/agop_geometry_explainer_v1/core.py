import hashlib
import json
from pathlib import Path
import sys
from functools import lru_cache

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'agop_mem_native_v1'
GEOMETRY=HERE.parent/'agop_mean_residual_geometry_v1'
sys.path.insert(0,str(PARENT))
from native import Host, SOURCE, NeighborFinder, native_attribute
from selection import native_select, kl_from_logits, qualify_selection

SEED=2026110113
STOPS=[142000,146000,150000]
BUDGETS=[1,2,3,4,5]
GEOMETRY_METHODS=['mean_direction','mean_residual','agop8','agop_full_span',
                  'target_gradient']+[f'mean_random_{i}' for i in range(4)]


def write(path,obj):
    def scalar(value):
        if isinstance(value,np.generic):return value.item()
        raise TypeError(type(value).__name__)
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False,default=scalar)+'\n')


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def verify(filename):
    lock=json.loads((HERE/filename).read_text())
    for path,digest in lock['files'].items():assert sha(path)==digest,path
    return lock


def structural_candidates(events,cases,stop):
    pending={};records={}
    for start in range(0,stop,100):
        if start>=stop-2000:
            for node,record in pending.items():records.setdefault(node,{})[record[0]]=record
        batch=events.iloc[start:start+100]
        for column,other in [('u','i'),('i','u')]:
            for node,neighbour,t,e in zip(batch[column],batch[other],batch.ts,batch['idx']):
                pending[int(node)]=(float(t),int(node),int(neighbour),int(e))
    for node,record in pending.items():records.setdefault(node,{})[record[0]]=record
    times={node:np.array(sorted(values)) for node,values in records.items()}
    @lru_cache(None)
    def trace(node,threshold,depth):
        if depth==0 or node not in times:return frozenset()
        ts=times[node]
        index=len(ts)-1 if threshold is None else int(np.searchsorted(ts,threshold))-1
        if index<0:return frozenset()
        t,source,dest,event=records[node][float(ts[index])]
        return frozenset({event})|trace(source,t,depth-1)|trace(dest,t,depth-1)
    adj=[[] for _ in range(int(max(events.u.max(),events.i.max()))+1)]
    for row in events.iloc[:stop].itertuples():
        adj[row.u].append((row.i,row.idx,row.ts));adj[row.i].append((row.u,row.idx,row.ts))
    finder=NeighborFinder(adj,uniform=False)
    result={}
    for case in cases:
        roots=[case['source'],case['destination']]
        neighbours,edges,_=finder.get_temporal_neighbor(np.array(roots),np.full(2,case['timestamp']),n_neighbors=10)
        support=set(map(int,edges.ravel()))-{0}
        for node in roots+neighbours.ravel().tolist():support.update(trace(int(node),None,5))
        result[case['id']]=sorted(support)
    return result


def logits(host,memory,sources,destinations,timestamp):
    sources=np.asarray(sources,dtype=np.int64);destinations=np.asarray(destinations,dtype=np.int64)
    nodes=np.r_[sources,destinations]
    embeds=host.model.embedding_module.compute_embedding_original(
        memory,nodes,np.full(len(nodes),timestamp),1,n_neighbors=10)
    return host.model.affinity_score(embeds[:len(sources)],embeds[len(sources):]).reshape(-1)


def node_gradients(host,memory,node,sources,destinations,timestamp):
    x=memory[node].detach().clone().requires_grad_(True)
    bound=memory.index_copy(0,torch.tensor([node]),x[None,:])
    z=logits(host,bound,sources,destinations,timestamp)
    gs=[torch.autograd.grad(z[i],x,retain_graph=i+1<len(z))[0].numpy() for i in range(len(z))]
    return z.detach().numpy(),np.stack(gs)


def bases_from_gradients(gs,seed):
    a=gs.T@gs/len(gs)
    values,vectors=np.linalg.eigh((a+a.T)/2)
    order=np.argsort(values)[::-1];values=values[order].clip(0);vectors=vectors[:,order]
    mu=gs.mean(axis=0);fallback=bool(np.linalg.norm(mu)<=1e-12)
    u=vectors[:,0] if fallback else mu/np.linalg.norm(mu)
    complement=np.linalg.qr(np.column_stack([u,np.eye(172)]))[0][:,1:]
    b=complement.T@a@complement
    rv,re=np.linalg.eigh((b+b.T)/2)
    residual=complement@re[:,np.argsort(rv)[::-1][:7]]
    rank=int(np.sum(values>max(values[0]*1e-10,1e-20)))
    bases={'mean_direction':u[:,None],'mean_residual':np.column_stack([u,residual]),
           'agop8':vectors[:,:8],'agop_full_span':vectors[:,:rank]}
    rng=np.random.default_rng(seed)
    for i in range(4):
        random=rng.normal(size=(172,7));random-=u[:,None]*(u@random)[None,:]
        bases[f'mean_random_{i}']=np.column_stack([u,np.linalg.qr(random)[0]])
    error=max(float(np.max(np.abs(q.T@q-np.eye(q.shape[1])))) if q.shape[1] else 0. for q in bases.values())
    assert error<1e-10,error
    return bases,{'mean_fallback':fallback,'empirical_rank':rank,'orthogonality_error':error},values
