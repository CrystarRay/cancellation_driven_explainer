"""Independent forward path-length generating functions for the complete native commit stream."""
from collections import Counter,defaultdict
import json
from math import log10
import numpy as np,pandas as pd
from census import ROOT,Dataset,msg_rows


def main():
    d=Dataset();groups=d.train_batches+d.val_batches+d.batches(d.test)
    messages=[msg_rows(g) for g in groups]
    query_by_batch=defaultdict(list)
    final={}
    for q in pd.read_csv(ROOT/'tables/queries.csv').itertuples():
        with np.load(ROOT/f'traces/q{q.query}.npz') as tr:
            nodes=Counter(int(n) for level in (0,1,2) for n in tr[f'nodes{level}'].ravel() if n)
            direct=sum(np.count_nonzero(tr[f'edges{l}']) for l in (1,2))
        final[q.query]=(nodes,int(direct));query_by_batch[q.batch].append(q.query)
    nmax=int(max(d.events.u.max(),d.events.i.max()))+1
    masses=[0]*nmax
    # Every coefficient is bounded by the total positive mass. This preliminary scalar pass
    # establishes a sufficient limb width for lossless base-2^width packed polynomials.
    max_mass=0
    for nodes,peers,_,_ in messages[:max(query_by_batch)]:
        new=[1+masses[n]+masses[p] for n,p in zip(nodes,peers)]
        for n,m in zip(nodes,new):masses[n]=m
        if new:max_mass=max(max_mass,max(new))
    slots=max(sum(v[0].values())+v[1] for v in final.values())
    width=(slots*(max_mass+1)).bit_length()
    mask=(1<<width)-1;poly=[0]*nmax;rows=[]
    for b,(ns,peers,_,_) in enumerate(messages):
        for query in query_by_batch.get(b,[]):
            nodes,direct=final[query]
            total=direct+sum(c*poly[n] for n,c in nodes.items())
            size=total.bit_length()//width+1
            counts=[(total>>(width*k))&mask for k in range(size)]
            tab=pd.read_csv(ROOT/f'tables/events_{query}.csv.gz',usecols=['path_count','max_depth'],dtype={'path_count':str})
            assert sum(counts)==sum(map(int,tab.path_count))
            assert max(i for i,c in enumerate(counts) if c)==int(tab.max_depth.max())
            for depth,c in enumerate(counts):
                if c:rows.append(dict(query=query,depth=depth,path_count=str(c),log10_paths=log10(c)))
        if b>=max(query_by_batch):break
        # A native commit introduces one feature-row path at depth one and advances the
        # lengths of all paths arriving at its recipient and partner states together.
        new=[(1+poly[n]+poly[p])<<width for n,p in zip(ns,peers)]
        for n,p in zip(ns,new):poly[n]=p
    pd.DataFrame(rows).to_csv(ROOT/'tables/path_length_distribution.csv.gz',index=False)
    print('Forward-vs-backward total path count and maximum depth match across',len(final),'queries; limb bits',width)
if __name__=='__main__':main()
