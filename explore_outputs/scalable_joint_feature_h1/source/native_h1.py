"""Full-history native TGN intervention oracle. State references identify native commits."""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parent
STORE = ROOT / 'contexts'
sys.path.insert(0, str(EXP / 'long_range_feature_attribution_h0' / 'source'))
import native_h0
from depth_graph import msg_rows, tree

m3 = native_h0.m3
dataset = native_h0.dataset
net_record = native_h0.net_record


@lru_cache(1)
def schedule():
    data = dataset()
    groups = data.train_batches + data.val_batches + data.batches(data.test)
    records = [msg_rows(g) for g in groups]
    max_node = max(max(row[0]) for row in records)
    prev = np.zeros(max_node + 1, dtype=np.int64)
    heads = [prev.copy()]
    starts = [1]
    H, P, T, E = [np.zeros(1,dtype=int)], [np.zeros(1,dtype=int)], [np.zeros(1)], [np.zeros(1,dtype=int)]
    last = np.zeros_like(prev, dtype=np.float64)
    for nodes, peers, edges, times in records:
        H.append(prev[nodes])
        P.append(prev[peers])
        T.append(times-last[nodes])
        E.append(edges)
        starts.append(starts[-1] + len(nodes))
        prev[nodes] = np.arange(starts[-2], starts[-1])
        last[nodes] = times
        heads.append(prev.copy())
    return groups, records, np.array(starts), np.concatenate(H), np.concatenate(P), np.concatenate(T), np.concatenate(E), heads


def hash_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def prepare(seed):
    """Persist every committed recipient state once, independent of query/group membership."""
    start = time.perf_counter()
    folder = STORE / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder/'states.npy'
    meta_path = folder/'prepare.json'
    if state_path.exists() and meta_path.exists():
        return
    net, ck = net_record(seed)
    groups, records, offsets, *_ = schedule()
    mem, last = m3.empty(net)
    tmp = folder/f'states-{os.getpid()}.npy'
    states = np.lib.format.open_memmap(tmp, mode='w+', dtype='float64', shape=(int(offsets[-1]),172))
    states[0] = 0
    native_s = 0
    for b,g in enumerate(groups):
        tic = time.perf_counter()
        mem,last = m3.replay_step(net,mem,last,g)
        native_s += time.perf_counter() - tic
        states[offsets[b]:offsets[b+1]] = mem[records[b][0]].numpy()
    states.flush()
    del states
    os.replace(tmp,state_path)
    record = dict(checkpoint=ck, update_records=int(offsets[-1]-1), commits=len(groups),
                  dtype='float64', native_seconds=native_s, build_seconds=time.perf_counter()-start,
                  file_bytes=state_path.stat().st_size, sha256=hash_file(state_path),
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    meta_path.write_text(json.dumps(record,indent=2)+'\n')
    print(seed, record['native_seconds'], record['file_bytes'], flush=True)


@lru_cache(3)
def states(seed):
    folder = STORE/f'seed{seed}'
    ck = net_record(seed)[1]
    record=json.loads((folder/'prepare.json').read_text())
    if ck['sha256'] != record['checkpoint']['sha256']:
        raise ValueError('Checkpoint mismatch')
    return np.load(folder/'states.npy',mmap_mode='r')


@lru_cache(1)
def queries():
    return pd.read_csv(ROOT/'tables/queries.csv').set_index('query')


@lru_cache(1)
def finder():
    data=dataset()
    return data.finder(pd.concat([data.train,data.val,data.test]))


@lru_cache(12)
def query_structure(query):
    row = queries().loc[query].to_dict()
    arrays = tree(row,finder())
    groups,rec,idx,h,p,t,e,heads=schedule()
    b=int(row['batch'])
    parents=np.concatenate([heads[b][arrays['nodes'+str(l)]] for l in (0,1,2)])
    needed=np.zeros(idx[b],dtype=bool)
    needed[parents]=True
    for j in range(b-1,-1,-1):
        group=np.arange(idx[j],idx[j+1])[needed[idx[j]:idx[j+1]]]
        needed[h[group]]=1
        needed[p[group]]=1
    needed[0]=False
    return row,arrays,needed


@lru_cache(12)
def scene(seed,query):
    row,tree_arrays,_=query_structure(query)
    a=dict(tree_arrays)
    net,_=net_record(seed)
    mem=states(seed)
    prev = schedule()[-1][int(row['batch'])]
    for l in (0,1,2):
        a['base'+str(l)] = mem[prev[a['nodes'+str(l)]]]
    ctx=m3.Context(net,None,row,None,arrays=a)
    z={0:ctx.base[0]}
    with torch.no_grad():
        for l in (1,2):
            st,nt,ef,mask=ctx.static[l]
            z[l]=net.embedding_module.aggregate(l,ctx.base[l],st,z[l-1].reshape(-1,10,172),nt,ef,mask)[0]
        net.set_neighbor_finder(finder())
        native=m3.native(net,torch.tensor(mem[prev]),row)
        factual=net.affinity_score(z[2][0:1],z[2][1:2]).item()
        assert abs(native-factual)<1e-8,(query,native,factual)
    return ctx,z,native


def map_edges(edges,events):
    out=np.zeros(edges.shape,dtype=np.int64)
    for i,event in enumerate(events,1):
        out[edges==event]=i
    return out


@lru_cache(128)
def cone(query,events):
    row,a,needed = query_structure(query)
    groups,_,s,h,p,gap,ev,heads=schedule()
    b=int(row['batch'])
    reachable=set(ev[:s[b]][needed]) | set(a["edges1"].ravel()) | set(a["edges2"].ravel())
    if any(event <= 0 or event not in reachable for event in events):
        raise ValueError("Donor absent from frozen query dependencies")
    owner=map_edges(ev[:s[b]],events)
    active=np.zeros(s[b],dtype=np.int64)
    count=0
    blocks=[]
    for j in range(b):
        ids=np.arange(s[j],s[j+1])
        uses=ids[needed[ids]&((owner[ids]!=0)|(active[h[ids]]!=0)|(active[p[ids]]!=0))]
        if not len(uses):
            continue
        blocks.append((j,uses,active[h[uses]],active[p[uses]],owner[uses]))
        active[uses]=np.arange(count+1,count+len(uses)+1)
        count+=len(uses)
    sinks={l:active[heads[b][a['nodes'+str(l)]]] for l in (0,1,2)}
    direct={l:map_edges(a['edges'+str(l)],events) for l in (1,2)}
    return blocks,sinks,direct,count


class HistoricalRows:
    def __init__(self,seed,query,events):
        tic=time.perf_counter()
        self.events=events
        self.level=len(events)
        self.seed=seed
        self.query=query
        if not self.level or len(set(events))!=self.level:
            raise ValueError('Expected distinct, nonempty donor event IDs')
        self.net,_=net_record(seed)
        self.x=self.net.edge_raw_features[list(events)].clone().flatten()
        self.ref=m3.event_reference(seed).repeat(len(events))
        self.ctx,self.fixed,self.native=scene(seed,query)
        mem=states(seed)
        groups,_,s,h,p,gap,ev,heads=schedule()
        blocks,sinks,direct,self.n_updates=cone(query,events)
        self.n_commits=len(blocks)
        self.memix={l:torch.from_numpy(sinks[l]) for l in (0,1,2)}
        self.edgeix={l:torch.from_numpy(direct[l]) for l in (1,2)}
        self.active={}
        child=self.memix[0]>0
        for l in (1,2):
            ax=(self.memix[l]>0)|(self.edgeix[l]>0).any(1)|child.reshape(-1,10).any(1)
            self.active[l]=torch.nonzero(ax).flatten()
            child=ax
        self.blocks=[]
        for j,ids,ih,ip,ie in blocks:
            hidden,peer,post=[torch.from_numpy(mem[idx]) for idx in (h[ids],p[ids],ids)]
            te=self.net.time_encoder(torch.tensor(gap[ids])[:,None]).squeeze(1)
            features=self.net.edge_raw_features[ev[ids]]
            self.blocks.append((torch.from_numpy(ih),torch.from_numpy(ip),torch.from_numpy(ie),hidden,peer,post,te,features))
        self.build_seconds=time.perf_counter()-tic

    def _read(self,update,x,change):
        b=len(x)
        z=self.ctx.base[0]+update(self.memix[0])
        for l in (1,2):
            ix=self.active[l]
            if not len(ix):
                z=self.fixed[l].expand(b,-1,-1)
                continue
            st,nt,ef,mask=self.ctx.static[l]
            def expand(v):
                return v[ix].expand(b,*v[ix].shape).flatten(0,1)
            raw=expand(ef)+change[:,self.edgeix[l][ix]].reshape(-1,10,172)
            here=self.ctx.base[l][ix]+update(self.memix[l][ix])
            children=z.reshape(b,-1,10,172)[:,ix].reshape(-1,10,172)
            embed=self.net.embedding_module.aggregate(l,here.flatten(0,1),expand(st),children,expand(nt),raw,expand(mask))[0]
            z=self.fixed[l].expand(b,-1,-1).index_copy(1,ix,embed.reshape(b,len(ix),172))
        return self.net.affinity_score(z[:,0],z[:,1]).ravel()+x[:,0]*0

    def __call__(self,x):
        if x.ndim!=2 or x.shape[1]!=172*self.level or x.dtype!=torch.float64:
            raise ValueError('Expected event-major float64 feature rows')
        b=len(x)
        zero=x.new_zeros(b,1,172)
        change=torch.cat([zero,(x-self.x).reshape(b,self.level,172)],1)
        differentiating=torch.is_grad_enabled() and x.requires_grad
        bank=zero if differentiating else x.new_zeros(b,self.n_updates+1,172)
        offset=1
        for ih,ip,ie,h,p,post,te,features in self.blocks:
            own=h+bank[:,ih]
            peer=p+bank[:,ip]
            edge=features+change[:,ie]
            inputs=torch.cat((own,peer,edge,te.expand_as(own)),2)
            new=self.net.memory_updater.memory_updater(inputs.flatten(0,1),own.flatten(0,1)).reshape_as(own)-post
            if differentiating:
                bank=torch.cat((bank,new),dim=1)
            else:
                bank[:,offset:offset+len(ih)]=new
            offset+=len(ih)
        return self._read(lambda ix:bank[:,ix],x,change)


def get_context(seed,query,events):
    return HistoricalRows(int(seed),int(query),tuple(int(e) for e in events))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    args=parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.seed)
