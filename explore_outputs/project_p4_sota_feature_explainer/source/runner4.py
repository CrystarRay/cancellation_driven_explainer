from bench4 import *
from search4 import *
from concurrent.futures import ProcessPoolExecutor
def variants(phase):
    if phase in ('dev','select'):return TRIALS.copy()
    lock='freeze' if phase in ('test','wide') else phase
    return {n:Config(**v) for n,v in read('locks/'+lock+'.json')['configs'].items()}
def roster(phase,width):
    if phase.startswith('prune_more'):return []
    if phase in ['dev','select','test']:return ['P','P2','P3','refresh','mask',*RANKS,*['wrap_'+n for n in RANKS],'owen_panel']
    return ['P2','P3'] if width!=8 else ['P','P2','P3']
def get_jobs(phase):
    stage='prune' if phase.startswith('prune_more') else {'wide':'test','refine':'combine'}.get(phase,phase)
    jobs=[]
    for ds in ('wiki','reddit'):
        refs=[r for r in read('COHORT_MANIFEST.json') if r['dataset']==ds and r['split']==stage]
        for ix,rec in enumerate(refs):
            if phase=='wide' and ix>=2:continue
            widths=[96] if phase=='wide' else [72]+([8] if stage in ('select','test','dev') and ix<2 else [])
            for w in widths:
                for seed in ([11,29,47] if stage=='test' and ds=='wiki' else [11] if ds=='wiki' else [0]):
                    jobs.append((phase,rec,seed,w, w==8 or (phase=='test' and ix<2 and w==72)))
    return jobs
def one(job):
    phase,rec,seed,d,greedy=job;ds,q=rec['dataset'],rec['query'];dest=OUT/f'runs/{phase}/{ds}_{q}_{seed}_{d}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'metrics.csv').exists():return
    st=time.perf_counter();g=game(rec,seed,d);setup=time.perf_counter()-st
    ks=(2,4) if d==8 else K;configs=variants(phase);names=roster(phase,d)
    if greedy:names+=['greedy','backward']
    selections={};trace={};attrs={};rows=[];cached={}
    def ranker(m,ri=0):
        key=m,ri
        if key not in cached:
            co=g.counts();t=time.perf_counter();a=credit(g,m,ri);cached[key]=(a,g.counts()-co,time.perf_counter()-t)
        return cached[key]
    for name in [*configs,*names]:
        path=greedy_path(g,ks,name=='backward') if name in ['greedy','backward'] else {}
        for k in ks:
            start=time.perf_counter();before=g.counts();aux={};tr=[];extra=np.zeros(4,int);over=0.
            if name in configs:s,tr,aux,c=solve(g,k,configs[name])
            elif name in ['P','P2','P3','refresh','mask']:s,tr,aux,c=prior(g,k,name)
            elif path:
                s,tr,cnt,elapsed=path[k];c=ranker('gradient')[0]
            elif name=='wrap_gradient':
                # Factual ranking and exchange slopes share the same single differentiation.
                s,tr,aux,c=solve(g,k,BASE)
            elif name=='owen_panel':
                vals=[ranker('owen',i) for i in range(3)]
                # Three independently obtained native Owen allocations inform linear search.
                slopes=np.zeros((25,g.n));slopes[:3]=[v[0] for v in vals]
                before=g.counts();start=time.perf_counter();s,tr,aux,c=solve(g,k,BASE,slopes=slopes)
                extra=sum(v[1] for v in vals);over=sum(v[2] for v in vals)
            else:
                m=name.replace('wrap_','');a,extra,over=ranker(m);before=g.counts();start=time.perf_counter()
                if name in RANKS:c=a;s=p.top(abs(a),k)
                else:
                    # Same starts from attribution signal and same factual signed swap forecasts.
                    s,tr,aux,c=solve(g,k,BASE,initial=a)
            calls,sec=(cnt,elapsed) if path else (g.counts()-before+extra,time.perf_counter()-start+over)
            tag=name+'.'+str(k);assert len(set(s))==k and np.isfinite(c).all()
            selections[tag]=list(map(int,s));attrs[tag]=c;trace[tag]={'trace':tr,'aux':aux}
            rows.append(dict(phase=phase,dataset=ds,query=q,seed=seed,d=d,method=name,k=k,worlds=calls[0],backwards=calls[2],grad_rows=calls[3],batches=calls[1],select_s=sec,setup=setup))
    save(dest/'selections.json',selections);np.savez_compressed(dest/'credits.npz',**attrs);save(dest/'trace.json',trace)
    if d==8:
        initial=OUT/f'runs/exact_initial/{ds}_{q}_{seed}_{d}'
        if initial.exists():
            import shutil
            for fname in ['oracle.npz','oracle.json']:shutil.copyfile(initial/fname,dest/fname)
        else:make_oracle(game(rec,seed,d),ks,dest)
        exact=np.load(dest/'oracle.npz');orat=read(dest/'oracle.json')['rows']
    rr=add_withheld(g);keys=list(dict.fromkeys(tuple(sorted(s)) for s in selections.values()));t=time.perf_counter()
    keep=g.evaluate(keys,rr);remove=g.evaluate(keys,rr,False);vt=time.perf_counter()-t
    np.savez_compressed(dest/'native.npz',masks=np.array([np.isin(range(d),s) for s in keys]),keep=keep,remove=remove,refs=g.refs,ids=g.ids,cols=g.cols,events=g.events,x=g.x,y=g.y)
    for row in rows:
        s=selections[row['method']+'.'+str(row['k'])];idx=keys.index(tuple(sorted(s)));row.update(index=idx,verification=2*len(rr),vseconds=vt/len(keys),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**stats(g.y,keep[idx],remove[idx]));row['warm_s']=row['select_s']+row['vseconds'];row['total_s']=row['warm_s']+setup
        if d==8:
            mask=sum(1<<i for i in s);j=list(exact['masks']).index(mask);opt=next(r for r in orat if r['k']==row['k']);tol=1e-8 if ds=='wiki' else 2e-5
            assert max(abs(exact['keep'][j]-keep[idx]))<tol
            val=abs(g.y-exact['keep'][j,:3]).mean();row.update(regret=val-opt['minimum'],optimum=opt['minimum'],oracle_worlds=read(dest/'oracle.json')['counts'][0],gap_closed=(opt['median']-val)/(opt['median']-opt['minimum']) if opt['median']-opt['minimum']>tol else None,relative_regret=(val-opt['minimum'])/opt['minimum'] if opt['minimum']>tol else None)
    pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False);print(phase,q,seed,d,flush=True)
def run(phase):
    jobs=get_jobs(phase);p.native.queries=p.wiki_index;p.assets();p.native.schedule()
    for s in set(j[2] for j in jobs)-{0}:p.native.net_record(s)
    with ProcessPoolExecutor(max_workers=min(len(jobs),int(os.environ.get('P4_WORKERS',12)))) as pool:list(pool.map(one,jobs))
if __name__=='__main__':run(sys.argv[1])
