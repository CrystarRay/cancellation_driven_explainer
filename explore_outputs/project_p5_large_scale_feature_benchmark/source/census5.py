"""Reverse native commit-DAG traversal with exact descendant unions and path multiplicity."""
from base5 import *
def wiki(rec):
    _,a,needed=p.native.query_structure(rec['query']);_,_,idx,h,peer,dt,ev,heads=p.native.schedule()
    ids=np.flatnonzero(needed);n=len(needed)
    direct=Counter(int(e) for l in (1,2) for e in a[f'edges{l}'].ravel() if e)
    sinks=Counter(int(v) for l in (0,1,2) for v in heads[rec['batch']][a[f'nodes{l}'].ravel()] if v)
    paths=dict(sinks);lo=np.full(n,10**8,np.int32);hi=np.full(n,-1,np.int32)
    lo[list(sinks)]=0;hi[list(sinks)]=0
    fan=np.bincount(np.r_[h[ids],peer[ids]],minlength=n);uses=np.bincount(ev[ids])
    descendants={};saved={};events={}
    for rank,ix in enumerate(ids[::-1]):
        ix=int(ix);e=int(ev[ix]);down=descendants.pop(ix,0)|(1<<rank);ways=paths.pop(ix,0)
        low=int(lo[ix])+1;high=int(hi[ix])+1;total=down.bit_count()
        if e in events:
            prev=events[e];total=(saved.pop(e)|down).bit_count()
            events[e]=(min(low,prev[0]),max(high,prev[1]),prev[2]+ways,total,max(prev[4],int(fan[ix])),prev[5]+1)
        else:
            if uses[e]>1:saved[e]=down
            events[e]=(low,high,ways,total,int(fan[ix]),1)
        for par in (int(h[ix]),int(peer[ix])):
            if not par:continue
            descendants[par]=descendants.get(par,0)|down;paths[par]=paths.get(par,0)+ways
            if low<lo[par]:lo[par]=low
            if high>hi[par]:hi[par]=high
    rows=[]
    for e in sorted(set(events)|set(direct)):
        l,t,w,aff,fanout,inj=events.get(e,(0,0,0,0,0,0));slots=direct[e]
        rows.append((e,'mixed' if slots and w else 'direct' if slots else 'recurrent',l,t,0,0,slots,w+slots,aff,fanout,inj))
    return rows,dict(reachable_commits=len(ids),shared_parent_states=int((fan[1:]>1).sum()),peak_fanout=int(fan[1:].max()))
def reddit(rec):
    finder=p.assets()[0].ngh_finder;src=np.array([rec['source'],rec['destination']]);tt=np.repeat(rec['time'],2)
    n1,e1,t1=finder.get_temporal_neighbor(src,tt,10);n2,e2,t2=finder.get_temporal_neighbor(n1.ravel(),t1.ravel(),10)
    # Native TGAT evaluates root src through layer 1 as well as its layer-2 neighbor slots.
    counts1=Counter(map(int,e1[e1>0]));counts2=Counter(map(int,e2[e2>0]))
    rows=[]
    for e in sorted(set(counts1)|set(counts2)):
        x,y=counts1[e],counts2[e];route='both_hops' if x and y else 'hop1' if x else 'hop2'
        rows.append((e,route,0,0,1 if x else 2,2 if y else 1,2*x+y,2*x+y,0,0,0))
    return rows,dict(reachable_commits=0,shared_parent_states=0,peak_fanout=0)
def run_one(rec):
    ds=rec['dataset'];q=rec['query'];t=time.perf_counter()
    rows,summary=(wiki if ds=='wiki' else reddit)(rec)
    z=pd.DataFrame(rows,columns='event route min_recurrent max_recurrent min_hop max_hop appearances paths affected_states state_fanout injections'.split())
    if ds=='wiki':
        # Count attention slots separately from memory paths.
        _,a,_=p.native.query_structure(q);slots=Counter(int(v) for l in (1,2) for v in a[f'edges{l}'].ravel() if v)
        assert all(slots[e]==n for e,n in zip(z.event,z.appearances))
    timeline=timeindex(ds);z['timestamp']=timeline.loc[z.event].to_numpy();z['age']=rec['time']-z.timestamp
    assert (z.age>0).all() and len(z)>=12
    z.to_csv(OUT/f'census/{ds}_{q}.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    frame=z[z.affected_states<=48].copy()
    # Sort a structural queue for each category, without any model outcomes.
    queues=[]
    if ds=='wiki':
        cond=[frame.appearances>0,frame.route=='mixed',(frame.route=='recurrent')&(frame.min_recurrent<=3),(frame.route=='recurrent')&frame.min_recurrent.between(4,8),(frame.route=='recurrent')&(frame.min_recurrent>=9),frame.appearances>0]
    else:cond=[frame.min_hop==1,frame.min_hop==2,frame.max_hop==2]
    for j,cnd in enumerate(cond):
        v=frame[cnd].sort_values(['age','event'],ascending=[j%3!=1,True]);queues.append(v.event.tolist())
    chosen=[]
    while len(chosen)<12:
        old=len(chosen)
        for queue in queues:
            while queue and queue[0] in chosen:queue.pop(0)
            if queue:chosen.append(queue.pop(0))
            if len(chosen)==12:break
        if old==len(chosen):break
    for e in frame.sort_values('age').event:
        if len(chosen)>=12:break
        if e not in chosen:chosen.append(int(e))
    assert len(chosen)==12
    summary.update(dataset=ds,query=q,split=rec['split'],history=int((timeline<rec['time']).sum()),reachable=len(z),raw_addresses=len(z)*172,capacity_eligible=len(frame),max_depth=int(z.max_recurrent.max()),max_age=float(z.age.max()),median_age=float(z.age.median()),multiple_paths=int((z.paths>1).sum()),oldest_event=int(z.loc[z.age.idxmax(),'event']),build_s=time.perf_counter()-t)
    pool={}
    for d,(n,h) in WIDTH.items():
        es=chosen[:n];cols=np.concatenate([j*172+np.random.default_rng([6301,e]).permutation(172)[:h] for j,e in enumerate(es)])
        pool[str(d)]=dict(events=es,cols=cols.tolist())
    return summary,dict(dataset=ds,query=q,pools=pool)
if __name__=='__main__':
    init();recs=read('QUERY_COHORTS.json')
    with ProcessPoolExecutor(max_workers=5) as ex:rows=list(ex.map(run_one,recs))
    tab('census.csv',[a for a,_ in rows]);save('CANDIDATE_POOL_MANIFEST.json',[v for _,v in rows]);state('G1.census','Census complete on all 56 links, including all reachable Wikipedia commit ancestors and two-layer native Reddit attention. Nested pools locked.')
