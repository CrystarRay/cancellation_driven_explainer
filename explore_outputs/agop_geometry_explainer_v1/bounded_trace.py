"""Evaluate the unchanged native LRP only for structurally requested records."""
from functools import lru_cache
import numpy as np
from core import NeighborFinder


def required_records(events,cases,stop):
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
    needed=set()
    @lru_cache(None)
    def visit(node,threshold,depth):
        if depth==0 or node not in times:return
        ts=times[node];i=len(ts)-1 if threshold is None else int(np.searchsorted(ts,threshold))-1
        if i<0:return
        t,source,dest,_=records[node][float(ts[i])]
        needed.add((node,t));visit(source,t,depth-1);visit(dest,t,depth-1)
    adj=[[] for _ in range(int(max(events.u.max(),events.i.max()))+1)]
    for r in events.iloc[:stop].itertuples():
        adj[r.u].append((r.i,r.idx,r.ts));adj[r.i].append((r.u,r.idx,r.ts))
    finder=NeighborFinder(adj,uniform=False)
    for case in cases:
        roots=[case['source'],case['destination']]
        neighbours,_,_=finder.get_temporal_neighbor(np.array(roots),np.full(2,case['timestamp']),n_neighbors=10)
        for node in roots+neighbours.ravel().tolist():visit(int(node),None,5)
    return needed


class BoundedTrace:
    def __init__(self,host,needed):
        self.host=host;self.needed=needed;self.original=host.model.get_updated_memory
        self.calls=0;self.max_chunk=0

    def record(self,nodes,messages,dictionaries):
        selected=[int(n) for n in sorted(set(nodes)) if messages.get(n) and
                  (int(n),float(messages[n][-1][1])) in self.needed]
        for start in range(0,len(selected),16):
            chunk=selected[start:start+16]
            self.original(chunk,messages,*dictionaries)
            self.calls+=1;self.max_chunk=max(self.max_chunk,len(chunk))

    def __call__(self,nodes,messages,*dictionaries):
        self.record(nodes,messages,dictionaries)
        memory,last=self.host.model.get_updated_memory_without_contribution(nodes,messages)
        return memory,last,*dictionaries
