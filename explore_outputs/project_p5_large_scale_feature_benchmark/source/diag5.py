from run5 import *
from strict4 import exclusion_bank,canonical
def columns(es):
    return np.concatenate([172*j+np.random.default_rng([6301,int(e)]).permutation(172)[:24] for j,e in enumerate(es)]).tolist()
def choosepool(r,mode):
    ds=r['dataset'];q=r['query'];z=pd.read_csv(OUT/f'census/{ds}_{q}.csv.gz',dtype={'paths':str})
    safe=z[z.affected_states<=48];level='min_recurrent' if ds=='wiki' else 'min_hop'
    if mode=='direct':es=safe[safe.appearances.gt(0) if ds=='wiki' else safe.min_hop.eq(1)].sort_values('age').event[:3].tolist()
    elif mode=='deep':es=safe[safe.route.eq('recurrent') if ds=='wiki' else safe.min_hop.eq(2)].sort_values([level,'age'],ascending=[False,True]).event[:3].tolist()
    else:
        v=pd.read_csv(OUT/'tables/signal.csv').query("kind=='whole_event' and dataset==@ds and query==@q").merge(z[['event',level]],on='event')
        v['magnitude']=abs(v.effect);v['deep_signal']=(v.magnitude>(.0001 if ds=='wiki' else .0005))&(v[level]>=(4 if ds=='wiki' else 2))
        es=v.sort_values(['deep_signal','magnitude'],ascending=False).event[:3].tolist()
    return dict(events=es,cols=columns(es)) if len(es)==3 else None
@lru_cache(None)
def block(ds):
    rs=[r for r in read('QUERY_COHORTS.json') if r['dataset']==ds];raw=p.raw(ds)
    return np.vstack([exclusion_bank(ds),raw[sorted(set(i for r in rs for i in r['fit_ids']))],*[np.asarray(raw[r['fit_ids']],float).mean(0)[None] for r in rs]])
def routejob(r,mode):
    pool=choosepool(r,mode);ds=r['dataset'];q=r['query'];seed=11 if ds=='wiki' else 0
    dest=OUT/f'runs/{mode}/{ds}_{q}_{seed}_72';dest.mkdir(exist_ok=True,parents=True)
    if not pool:save(dest/'ineligible.json',{'reason':'Fewer than three events in the registered pathway stratum'});return
    start=time.perf_counter();g=load_game(r,seed,pool);setup=time.perf_counter()-start
    rr=refs()[ds,q];coord=np.unique(g.cols%172);raw=p.raw(ds);seen=set(map(canonical,block(ds)[:,coord]));seen.update(canonical(u[g.cols]) for u in g.refs)
    ids=[]
    for e in r['eval_ids']:
        tag=canonical(raw[e,coord])
        if tag in seen:continue
        seen.add(tag);ids.append(e)
        if len(ids)==8:break
    assert len(ids)==8
    sel={};attrs={};tr={};records=[]
    for k in K:
        for name in ['P4','matched','P2','gradient']:
            start=time.perf_counter();cnt=g.counts()
            if name=='gradient':v=b.credit(g,'gradient');ss=p.top(abs(v),k);trace=[]
            else:ss,trace,_,v=wrap(g,k,name)
            cnt=g.counts()-cnt;tag=f'{name}.{k}';sel[tag]=ss;tr[tag]=trace;attrs[tag]=v
            records.append(dict(dataset=ds,query=q,seed=seed,k=k,d=72,method=name,tag=tag,worlds=cnt[0],back=cnt[2],select_s=time.perf_counter()-start))
    arraysave(dest,sel,tr,attrs)
    # Per-process references for this diagnostic only. Restore immediately, including on exception.
    prev=rr['unseen']
    try:rr['unseen']=ids;verify(g,records,sel,dest,setup,buildcost(ds,q))
    finally:rr['unseen']=prev
def test_signal(r):
    ds=r['dataset'];q=r['query'];seed=11 if ds=='wiki' else 0;pool=pools()[ds,q]['1152'];g=load_game(r,seed,pool)
    rng=np.random.default_rng([55612,q]);prev=set();rows=[]
    for d in WIDTH:
        eligible=pools()[ds,q][str(d)]['cols'];added=sorted(set(eligible)-prev);prev=set(eligible)
        cc=rng.choice(added,4,False);ss=[[np.flatnonzero(g.cols==j)[0]] for j in cc]
        t=time.perf_counter();aff=g.y-g.evaluate(ss,[0],False).ravel();dt=time.perf_counter()-t
        for j,v in zip(cc,aff):rows.append(dict(dataset=ds,query=q,width=d,event=g.events[j//172],coordinate=j%172,effect=v,kind='singleton',seconds=dt/4))
    # Replace all 172 original cells, including those outside the main game.
    mean=np.asarray(p.raw(ds)[r['fit_ids']],float).mean(0);v=np.tile(g.x,(len(g.events),1))
    for i in range(len(v)):v[i,i*172:(i+1)*172]=mean
    t=time.perf_counter();delta=g.y-g.value(v);dt=time.perf_counter()-t
    for e,x in zip(g.events,delta):rows.append(dict(dataset=ds,query=q,width=172,event=e,coordinate=-1,kind='whole_event',effect=x,seconds=dt/len(v)))
    return rows
def population(r):
    ds=r['dataset'];q=r['query'];seed=11 if ds=='wiki' else 0;z=pd.read_csv(OUT/f'census/{ds}_{q}.csv.gz',dtype={'paths':str});rng=np.random.default_rng([538621,q]);out=[]
    z['depth_bin']=np.searchsorted([0,3,8],z.min_recurrent,side='left') if ds=='wiki' else z.min_hop
    z['feasible']=z.affected_states<=48
    for (route,dep,eligible),v in z.groupby(['route','depth_bin','feasible']):
        for e in rng.choice(v.event,min(2,len(v)),False):
            cc=rng.choice(172,4,False).tolist();t=time.perf_counter()
            if int(v[v.event==e].affected_states.iloc[0])>4096:
                # Restore the exact factual prefix, then execute each native chronological suffix.
                checks=c.c3.checks;net,_=p.native.net_record(seed);groups=p.native.schedule()[0]
                batch=int(p.wiki_index().loc[e,'batch']);raw=p.raw(ds);mean=np.asarray(raw[r['fit_ids']],float).mean(0);orig=raw[e].copy()
                with torch.no_grad():
                    mem,last=checks.empty(net)
                    for group in groups[:batch]:mem,last=checks.replay_step(net,mem,last,group)
                    base=(mem,last,batch);y=p.native.scene(seed,q)[2];effects=[]
                    for j in cc:
                        value=orig.copy();value[j]=mean[j]
                        yy,_=checks.full_logit(net,groups,base,r['batch'],r,[int(e)],torch.tensor(value),slow=True);effects.append(float(y-yy))
                path='cold_native'
            else:
                g=load_game(r,seed,dict(events=[int(e)],cols=cc));effects=g.y-g.evaluate([[i] for i in range(4)],[0],False).ravel();path='exact_cone'
            elapsed=time.perf_counter()-t
            for j,x in zip(cc,effects):out.append(dict(dataset=ds,query=q,event=int(e),coordinate=j,effect=x,stratum=route+str(dep)+str(eligible),eligible=eligible,stratum_events=len(v),weight=len(v)*172/(min(2,len(v))*4),engine=path,seconds=elapsed/4))
    return out
def extra(r):
    ds=r['dataset'];seed=11 if ds=='wiki' else 0
    for mode in ['direct','deep','enriched']:routejob(r,mode)
    if r['window']==1:
        for d in WIDTH:mainjob((r,seed,d,'relative',pools()[ds,r['query']][str(d)],sorted(set(max(1,round(d*f)) for f in [.01,.05,.1]))))
if __name__=='__main__':
    init();recs=read('QUERY_COHORTS.json');dev=[r for r in recs if r['split']=='dev'];test=[r for r in recs if r['split']=='test']
    with ProcessPoolExecutor(max_workers=8) as ex:
        list(ex.map(extra,dev));tab('independent_signal.csv',sum(ex.map(test_signal,test),[]));tab('population_signal.csv',sum(ex.map(population,dev),[]))
