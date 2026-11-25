"""Common evaluation, with a fresh fitting-only game for every method roster."""
from enroll5 import *
import traceback
def instrument(g):
    stat={'forward_s':0.,'reverse_s':0.}
    for n,key in [('value','forward_s'),('grad','reverse_s')]:
        fn=getattr(g,n)
        def wrapped(x,fn=fn,key=key):
            t=time.perf_counter();v=fn(x);stat[key]+=time.perf_counter()-t;return v
        setattr(g,n,wrapped)
    return stat
def freshsets(g,k,limit):
    rng=np.random.default_rng([51511,g.fn.query,g.n,k]);sets=[np.sort(rng.choice(g.n,k,False)) for _ in range(limit)]
    return sets
def wrap(g,k,name,credit=None):
    if name in ['P4','matched']:return s.solve(g,k,cfg(name))
    if name in ['P','P2','P3','mask']:return b.prior(g,k,name)
    if name.startswith('wrap_'):return s.solve(g,k,s.BASE,initial=credit)
    if name.endswith('_guided'):return s.solve(g,k,s.BASE,slopes=credit)
    if name in ['grad_low','grad_high','grad_extended']:
        policy=replace(cfg('matched'),rounds={'grad_low':1,'grad_high':7,'grad_extended':18}[name])
        return s.solve(g,k,policy)
    raise ValueError(name)
def verify(g,records,selections,folder,context_s,pool_s):
    rr=withheld(g);sets=list(dict.fromkeys(tuple(sorted(row)) for row in selections.values()))
    t=time.perf_counter();yl=[];yr=[]
    for i in range(0,len(sets),12):
        ss=sets[i:i+12];yl.extend(g.evaluate(ss,rr));yr.extend(g.evaluate(ss,rr,False))
    elapsed=time.perf_counter()-t;yl=np.array(yl);yr=np.array(yr)
    ix={v:i for i,v in enumerate(sets)};native_folder=folder/'native.npz'
    np.savez_compressed(native_folder,cols=g.cols,events=g.events,x=g.x,reference_ids=g.ids,refs=g.refs,y=g.y,keep=yl,remove=yr,masks=np.asarray([np.isin(np.arange(g.n),a) for a in sets]))
    for row in records:
        mask=tuple(sorted(selections[row['tag']]));i=ix[mask];assert len(mask)==len(set(mask))==row['k']
        row.update(index=i,setup_s=context_s,pool_s=pool_s,verify_worlds=2*len(rr),verify_s=elapsed/len(sets),warm_s=row['select_s']+elapsed/len(sets),total_s=context_s+pool_s+row['select_s']+elapsed/len(sets),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,event_count=len(g.events),selected_events=len(set(g.cols[list(mask)]//172)),**c.stats(g.y,yl[i],yr[i]))
    pd.DataFrame(records).to_csv(folder/'metrics.csv',index=False)
def arraysave(folder,sel,tr,attrs):
    save(folder/'selections.json',sel);save(folder/'trace.json',tr);np.savez_compressed(folder/'credits.npz',**attrs)
def mainjob(job):
    r,seed,d,mode,pool,ks=job;ds=r['dataset'];q=r['query'];folder=OUT/f'runs/{mode}/{ds}_{q}_{seed}_{d}';folder.mkdir(exist_ok=True,parents=True)
    if (folder/'metrics.csv').exists():return
    t=time.perf_counter();g=load_game(r,seed,pool);context=time.perf_counter()-t
    timers=instrument(g);records=[];sel={};tr={};attrs={};cache={}
    def rank(m):
        if m not in cache:
            t=time.perf_counter();co=g.counts();v=b.credit(g,m);cache[m]=(v,g.counts()-co,time.perf_counter()-t)
        return cache[m]
    names=['P4','P2','P3','P','matched','gradient','midpoint','ig','wrap_ig','mask','random']
    if mode in ['direct','deep','enriched','relative']:names=['P4','P2','matched','gradient']
    for k in ks:
        for name in names:
            extra=np.zeros(4,int);at=0.;initial=None
            if name in ['gradient','midpoint','ig','wrap_ig']:initial,extra,at=rank(name.removeprefix('wrap_'))
            start=time.perf_counter();before=g.counts();oldtim=timers.copy()
            if name in ['gradient','midpoint','ig']:
                v=initial;ss=p.top(abs(v),k);trace=[]
            elif name=='random':
                options=freshsets(g,k,6);vals=g.evaluate(options,[0,1,2]);loss=np.abs(vals-g.y).mean(1);ss=options[loss.argmin()];v=np.array([]);trace=[{'candidates':options,'errors':loss}]
            else:ss,trace,_,v=wrap(g,k,name,initial)
            elapsed=time.perf_counter()-start+at;count=g.counts()-before+extra;tag=name+'.'+str(k)
            sel[tag]=list(map(int,ss));tr[tag]=trace;attrs[tag]=v
            records.append(dict(dataset=ds,query=q,seed=seed,d=d,k=k,method=name,tag=tag,worlds=int(count[0]),back=int(count[2]),grad_rows=int(count[3]),attr_s=at,forward_s=timers['forward_s']-oldtim['forward_s'],reverse_s=timers['reverse_s']-oldtim['reverse_s'],select_s=elapsed))
    arraysave(folder,sel,tr,attrs);verify(g,records,sel,folder,context,buildcost(ds,q));print(mode,ds,q,seed,d,flush=True)
@lru_cache(None)
def costs():return pd.read_csv(OUT/'tables/census.csv').set_index(['dataset','query']).build_s.to_dict()
def buildcost(ds,q):return costs()[ds,q]
def jobs(ph):
    rr=[r for r in read('QUERY_COHORTS.json') if r['split']==ph];out=[]
    for ds in DS:
        for r in [x for x in rr if x['dataset']==ds]:
            for seed in ([11,29,47] if ds=='wiki' and ph=='test' else [11] if ds=='wiki' else [0]):
                for d in WIDTH:out.append((r,seed,d,ph,pools()[ds,r['query']][str(d)],K))
    return out
def launch(ph):
    init();jj=jobs(ph)
    for seed in ([11,29,47] if ph=='test' else [11]):p.native.net_record(seed)
    if ph=='test':assert (OUT/'locks/test.json').exists()
    with ProcessPoolExecutor(max_workers=int(os.environ.get('P5_WORKERS','28'))) as ex:list(ex.map(mainjob,jj))
    if ph=='dev':
        z=pd.concat([pd.read_csv(f) for f in (OUT/'runs/dev').glob('*/metrics.csv')]);med=z[z.method=='P2'].groupby('dataset').panel.median().to_dict()
        save('locks/test.json',dict(target=med,source={f.name:c.digest(f) for f in (OUT/'source').glob('*.py')},cohorts=c.digest(OUT/'QUERY_COHORTS.json'),references=c.digest(OUT/'REFERENCE_MANIFEST.json'),pools=c.digest(OUT/'CANDIDATE_POOL_MANIFEST.json')))
        state('A.dev','All five nested widths and four feature budgets measured. Dataset-specific quality targets locked using development P2.')
if __name__=='__main__':launch(sys.argv[1])
