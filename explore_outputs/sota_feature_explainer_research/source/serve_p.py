"""Prepare native historical queries outside the locked benchmark by event ID."""
from game_p import Game
from p_core import native, F1, pd, np, lru_cache
@lru_cache(1)
def wiki_index():
    groups=native.schedule()[0]
    return pd.concat([pd.DataFrame(dict(source=u,destination=v,time=t,query=e,batch=i)) for i,(u,v,t,e) in enumerate(groups)],ignore_index=True).set_index('query',verify_integrity=True).astype({'source':object,'destination':object})
def structural_donors(edges,ids):
    if ids is None:
        # First available recent direct neighbor on either endpoint, then fill from the other.
        order=[]
        for e in np.asarray(edges)[:,::-1].T.ravel():
            if e and int(e) not in order:order.append(int(e))
            if len(order)==2:break
        ids=order
    ids=tuple(map(int,ids))
    if len(ids)!=2 or len(set(ids))!=2 or min(ids)<1:raise ValueError('Two distinct eligible historical event IDs are required')
    return ids
def prepare(query,seed,dataset,donors=None):
    if dataset=='wikipedia':
        index=wiki_index()
        row=index.loc[query]
        if row.batch<=pd.read_csv(F1/'cohort.csv').query("split=='fit'").batch.max():raise ValueError('Query precedes the frozen fitting reference')
        native.queries=wiki_index  # Existing cached entries agree on all native query fields.
        _,tree,needed=native.query_structure(query)
        ids=structural_donors(tree['edges2'],donors)
        seen=np.unique(np.r_[tree['edges1'].ravel(),tree['edges2'].ravel(),native.schedule()[6][:len(needed)][needed]])
        if not all(i in seen for i in ids):raise ValueError('Donor outside the qualified computation graph')
        fn=native.get_context(seed,query,ids);cols=np.concatenate([j*172+np.random.default_rng([618920,i]).permutation(172)[:32] for j,i in enumerate(ids)])
        return Game(fn,cols)
    from reddit_p import assets,RedditRows
    net,df=assets();row=df.loc[df.e_idx==query].iloc[0]
    if row.ts<=df.ts.iloc[int(.7*len(df))-1]:raise ValueError('Query precedes the Reddit fitting panel')
    nodes=np.array([row.u,row.i],int);_,edge,_=net.ngh_finder.get_temporal_neighbor(nodes,np.repeat(row.ts,2),10)
    ids=structural_donors(edge,donors)
    if not all(i in edge for i in ids):raise ValueError('Reddit serving supports direct historical donors')
    fn=RedditRows(dict(query=query,source=int(row.u),destination=int(row.i),time=row.ts,first=ids[0],second=ids[1]))
    return Game(fn,fn.cols,fn.references)
