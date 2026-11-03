"""Common candidates from event/update structure alone; no model or LRP values."""
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from native import HERE, NeighborFinder, write, sha


def main():
    plan=json.loads((HERE/'CASES.json').read_text())
    events=pd.read_csv(HERE/'data/ml_wikipedia.csv').iloc[:plan['stop']]
    pending={};records={}
    for start in range(0,len(events),100):
        if start>=plan['trace_start']:
            for node,record in pending.items():
                records.setdefault(node,{})[record[0]]=record
        batch=events.iloc[start:start+100]
        # Last-message aggregation; native code appends all source messages and
        # then all destination messages. A positive node's old queue is cleared.
        for column,other in [('u','i'),('i','u')]:
            for node,neighbor,t,e in zip(batch[column],batch[other],batch.ts,batch['idx']):
                pending[int(node)]=(float(t),int(node),int(neighbor),int(e))
    # Effective query-time memory applies all pending messages before prediction.
    for node,record in pending.items():
        records.setdefault(node,{})[record[0]]=record
    times={node:np.array(sorted(values)) for node,values in records.items()}

    @lru_cache(None)
    def trace(node,threshold,depth):
        if depth==0 or node not in times:return frozenset()
        ts=times[node]
        i=len(ts)-1 if threshold is None else int(np.searchsorted(ts,threshold))-1
        if i<0:return frozenset()
        t,source,dest,event=records[node][float(ts[i])]
        return frozenset({event})|trace(source,t,depth-1)|trace(dest,t,depth-1)

    adj=[[] for _ in range(int(max(events.u.max(),events.i.max()))+1)]
    # Include nodes appearing only in later test queries, with empty history.
    maximum=max([len(adj)-1]+[max(c['source'],c['destination']) for c in plan['cases']])
    adj.extend([] for _ in range(maximum+1-len(adj)))
    for r in events.itertuples():
        adj[r.u].append((r.i,r.idx,r.ts));adj[r.i].append((r.u,r.idx,r.ts))
    finder=NeighborFinder(adj,uniform=False)
    candidates={}
    for case in plan['cases']:
        roots=[case['source'],case['destination']]
        neighbors,edges,_=finder.get_temporal_neighbor(np.array(roots),np.full(2,case['timestamp']),n_neighbors=10)
        support=set(map(int,edges.ravel()))-{0}
        for node in roots+neighbors.ravel().tolist():
            support.update(trace(int(node),None,5))
        candidates[case['id']]=sorted(support)
    write(HERE/'CANDIDATES.json',{'construction':'history-only topology and last-message dependency structure; no checkpoint, gradients or LRP values',
        'cases':candidates,'source_sha256':sha(__file__),
        'candidate_counts':[len(candidates[c['id']]) for c in plan['cases']]})
    print('History-only candidate counts:',[len(candidates[c['id']]) for c in plan['cases']])

if __name__=='__main__':main()
