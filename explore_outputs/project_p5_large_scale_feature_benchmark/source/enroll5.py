from base5 import *
from strict4 import exclusion_bank,canonical
@lru_cache(None)
def pools():return {(r['dataset'],r['query']):r['pools'] for r in read('CANDIDATE_POOL_MANIFEST.json')}
@lru_cache(None)
def refs():return {(r['dataset'],r['query']):r for r in read('REFERENCE_MANIFEST.json')}
def reference_lock():
    rows=read('QUERY_COHORTS.json');out=[]
    for ds in DS:
        raw=p.raw(ds);rr=[r for r in rows if r['dataset']==ds]
        bank=np.vstack([exclusion_bank(ds),np.asarray(raw[sorted({i for r in rr for i in r['fit_ids']})],float),*[np.asarray(raw[r['fit_ids']],float).mean(0)[None] for r in rr]])
        prior=[];stage=None
        for r in rr:
            if stage!=r['split']:
                stage=r['split']
                if prior:bank=np.vstack([bank,raw[prior]]);prior=[]
            cols=np.unique(np.array(pools()[ds,r['query']]['72']['cols'])%172)
            fit0=np.asarray(raw[r['fit_ids']],float).mean(0);seen={canonical(fit0[cols])};fit=[]
            for e in r['fit_ids']:
                tag=canonical(raw[e,cols])
                if tag not in seen:seen.add(tag);fit.append(e)
                if len(fit)==24:break
            assert len(fit)==24
            block=bank[:,cols];seen.update(canonical(row) for row in block)
            unseen=[];dist=[]
            for e in r['eval_ids']:
                val=raw[e,cols];tag=canonical(val)
                if tag in seen:continue
                seen.add(tag);unseen.append(e);dist.append(float(np.linalg.norm(block-val,axis=1).min()))
                if len(unseen)==8:break
            assert len(unseen)==8 and min(dist)>0
            prior.extend(unseen);out.append(dict(dataset=ds,query=r['query'],fit=fit,unseen=unseen,excluded_rows=len(bank),min_dist=min(dist),hashes=[hashlib.sha256(canonical(raw[e,cols])).hexdigest() for e in unseen]))
    save('REFERENCE_MANIFEST.json',out)
def load_game(r,seed,pool,custom_refs=False):
    ds=r['dataset'];rec=dict(r,**pool);ev=tuple(map(int,pool['events']));cols=np.array(pool['cols'],int);raw=p.raw(ds)
    fn=p.native.get_context(seed,r['query'],ev) if ds=='wiki' else p.RedditThree(rec)
    x=fn.x.numpy();panel=refs()[ds,r['query']];ids=[-1,*panel['fit']]
    fit=np.vstack([np.asarray(raw[r['fit_ids']],float).mean(0),raw[panel['fit']]])
    rv=np.tile(x,(25,1));rv[:,cols]=fit[:,cols%172];fn.ref=torch.from_numpy(rv[0].copy())
    g=p.Game(fn,cols,rv);g.ids=ids;g.rec=rec
    return g
def withheld(g):
    old=g.refs;ds=g.rec['dataset'];r=refs()[ds,g.fn.query];ids=r['unseen'];new=np.tile(g.x,(len(ids),1));new[:,g.cols]=p.raw(ds)[np.ix_(ids,g.cols%172)]
    g.refs=np.vstack([old,new]);g.ids=[*g.ids,*ids];g.dx=g.x-g.refs
    return [0,1,2,*range(25,33)]
def audit_signal(r,seed,d):
    pool=pools()[r['dataset'],r['query']][str(d)];g=load_game(r,seed,pool);cols=g.cols;prev=WIDTH[list(WIDTH)[list(WIDTH).index(d)-1]] if d!=72 else (0,0)
    prevcols=set(pools()[r['dataset'],r['query']][str(list(WIDTH)[list(WIDTH).index(d)-1])]['cols']) if d!=72 else set()
    added=np.flatnonzero(~np.isin(cols,list(prevcols)));rng=np.random.default_rng([610,r['query'],d]);sample=rng.choice(added,min(16,len(added)),False)
    before=time.perf_counter();effects=g.y-g.evaluate([[i] for i in sample],[0],False).ravel()
    return [dict(dataset=r['dataset'],query=r['query'],width=d,event=g.events[cols[i]//172],coordinate=cols[i]%172,effect=e,kind='singleton',phase=r['split'],seconds=(time.perf_counter()-before)/len(sample)) for i,e in zip(sample,effects)]
def check(r):
    ds=r['dataset'];seed=11 if ds=='wiki' else 0;rows=[]
    for d in [72,1152]:
        g=load_game(r,seed,pools()[ds,r['query']][str(d)]);qc=c.qualify(g)
        t=time.perf_counter();cold=c.nativecheck(g,g.points([range(8)],[0])[0]);cs=time.perf_counter()-t
        ix=[range(8),range(16)];ww=g.points(ix,[0,1,2]);t=time.perf_counter();ys=np.array([g.value(w[None])[0] for w in ww]);serial=time.perf_counter()-t;t=time.perf_counter();yb=g.value(ww);batch=time.perf_counter()-t
        tol=1e-8 if ds=='wiki' else 1e-4
        assert np.max(abs(ys-yb))<tol and max(abs(g.evaluate([range(d)],[0,1,2]).ravel()-g.y))<tol and max(abs(g.evaluate([[]],[0,1,2]).ravel()-g.value(g.refs[:3])))<tol
        rows.append(dict(dataset=ds,query=r['query'],d=d,cold_error=cold,cold_seconds=cs,serial=serial,batch=batch,batch_error=max(abs(ys-yb)),**qc))
    return rows
def signal(r):
    ds=r['dataset'];seed=11 if ds=='wiki' else 0;rows=sum([audit_signal(r,seed,d) for d in WIDTH],[])
    frame=pd.read_csv(OUT/f'census/{ds}_{r["query"]}.csv.gz',dtype={'paths':str});rng=np.random.default_rng([619,r['query']])
    feasible=frame[frame.affected_states<=2048].copy()
    feasible['stratum']=np.where(feasible.appearances>0,feasible.route,np.where(feasible.min_recurrent<=3,'short',np.where(feasible.min_recurrent<=8,'medium','deep')))
    for category,z in feasible.groupby('stratum'):
        for e in rng.choice(z.event,min(4,len(z)),False):
            pop=dict(events=[int(e)],cols=list(range(172)));g=load_game(r,seed,pop);start=time.perf_counter();effect=g.y-g.value(g.refs[:1])[0];v=z[z.event==e].iloc[0]
            rows.append(dict(dataset=ds,query=r['query'],width=172,event=int(e),coordinate=-1,effect=effect,kind='whole_event',phase='dev',route=category,affected=int(v.affected_states),depth=int(v.min_recurrent),seconds=time.perf_counter()-start))
    return rows
if __name__=='__main__':
    init();reference_lock();rr=read('QUERY_COHORTS.json')
    with ProcessPoolExecutor(max_workers=2) as ex:checks=sum(ex.map(check,[r for r in rr if r['split']=='qual']),[])
    tab('qualification.csv',checks);state('G0.native','Independent cold replay, gradient FD, batched parity and keep endpoints passed at widths 72 and 1152 on both models.')
    with ProcessPoolExecutor(max_workers=6) as ex:events=sum(ex.map(signal,[r for r in rr if r['split']=='dev']),[])
    tab('signal.csv',events);state('G1.signal','Prespecified ring singleton and stratified whole-event native measurements saved. Deep signal diagnostics retain sampling costs and censoring.')
