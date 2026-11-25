"""Run one immutable phase, write masks before joining held-out reference values."""
from solver3 import *
from concurrent.futures import ProcessPoolExecutor
import os
RANK=['gradient','midpoint','ig','ablation','owen']
P2CFG=old.Config(**p.load('locks/freeze.json')['configs']['final'])
def choices(phase):
    if phase.startswith('prune_step_'):return {k:Policy(**v) for k,v in read('locks/'+phase+'.json')['variants'].items()},[]
    if phase in ('dev','tournament'):
        vals=VAR.copy()
        if phase=='tournament' and (OUT/'locks/cancellation.json').exists() and read('locks/cancellation.json')['eligible']:vals['B_penalty']=replace(BASE,cancel=.1)
        return vals,['P2','project_p','gradient']
    if phase in ('combine','refine','prune','test','wide'):
        vals={k:Policy(**v) for k,v in read('locks/'+('freeze' if phase in ('test','wide') else phase)+'.json')['variants'].items()}
        return vals,(['P2','project_p','greedy6','static','refresh',*RANK,'mask_original'] if phase=='test' else ['P2','project_p'])
def execute(g,k,name,variants):
    if name in variants:return search(g,k,variants[name])
    if name=='P2' or name=='mask_original':return old.solve(g,k,P2CFG if name=='P2' else old.CONFIG['D_mask'],floor(g.rec['dataset']))
    if name in RANK:
        c=ranked(g,name);return p.top(abs(c),k),[],{},c
    return existing(g,k,name)
def verify(g,selections):
    g.refs,g.ids=p.reference_rows(g.rec,g.x,True);g.dx=g.x-g.refs
    rr=[0,1,2,*range(25,33)]
    sep=np.linalg.norm(g.refs[25:,None,g.cols]-g.refs[None,:25,g.cols],axis=-1);assert sep.min()>0
    keys=list(dict.fromkeys(tuple(sorted(v)) for v in selections.values()))
    t=time.perf_counter();keep=g.evaluate(keys,rr);remove=g.evaluate(keys,rr,False)
    return keys,keep,remove,time.perf_counter()-t,float(sep.min())
def metrics(y,keep,remove,tau):
    err=abs(y-keep);d=y-remove;sup=(1 if y>=0 else -1)*d
    return dict(in_mean=err[:3].mean(),in_worst=err[:3].max(),out_mean=err[3:].mean(),out_tail=np.sort(err[3:])[-2:].mean(),out_worst=err[3:].max(),suppression=sup[:3].mean(),minimum=sup[:3].min(),attain=int(min(sup[:3])>=tau),absolute=abs(d[:3]).mean(),out_suppression=sup[3:].mean())
def one(job):
    phase,rec,seed=job;q=rec['query'];ds=rec['dataset'];folder=OUT/f'runs/{phase}/{ds}_{q}_{seed}'
    if (folder/'metrics.csv').exists():return
    folder.mkdir(parents=True,exist_ok=True);variants,others=choices(phase);start=time.perf_counter();g=open_game(rec,seed);setup=time.perf_counter()-start
    sel={};traces={};credits={};rows=[]
    for method in list(variants)+others:
        shared=None
        for k in K:
            start=time.perf_counter();before=g.counts()
            if method in RANK and shared is not None:
                c,calls,seconds=shared;s=p.top(abs(c),k);tr=[];aux={}
            else:
                s,tr,aux,c=execute(g,k,method,variants);calls=g.counts()-before;seconds=time.perf_counter()-start
                if method in RANK:shared=(c,calls,seconds)
            assert len(set(s))==k and min(s)>=0 and max(s)<g.n
            key=f'{method}.{k}';sel[key]=list(map(int,s));traces[key]=dict(trace=tr,details=aux);credits[key]=c
            rows.append(dict(dataset=ds,query=q,seed=seed,k=k,method=method,phase=phase,worlds=calls[0],backwards=calls[2],gradworlds=calls[3],batches=calls[1],seconds=seconds,setup=setup,updates=g.fn.n_updates))
    write(folder/'selection.json',sel);write(folder/'traces.json',traces);np.savez_compressed(folder/'attribution.npz',**credits)
    single=None
    if phase=='dev':
        single=g.y-g.evaluate([[i] for i in range(g.n)],[0,1,2],False);single=single.T
    keys,keep,remove,vt,sep=verify(g,sel);masks=np.array([np.isin(np.arange(g.n),m) for m in keys])
    np.savez_compressed(folder/'native.npz',masks=masks,keep=keep,remove=remove,refs=g.refs,ids=g.ids,x=g.x,cols=g.cols,events=g.events,y=g.y)
    if single is not None:np.save(folder/'singletons.npy',single)
    lookup={s:i for i,s in enumerate(keys)}
    for r in rows:
        i=lookup[tuple(sorted(sel[f"{r['method']}.{r['k']}"]))];r.update(index=i,verify=22,verify_s=vt/len(keys),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,ref_separation=sep,**metrics(g.y,keep[i],remove[i],floor(ds)))
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
    print(phase,ds,q,seed,flush=True)
def run(phase):
    subset={'refine':'combine','wide':'test'}.get(phase,phase);rows=[r for r in read('locks/cohorts.json') if r['split']==('prune' if phase.startswith('prune_step_') else subset)]
    if phase=='wide':
        rows=sum(([r for r in rows if r['dataset']==ds][:2] for ds in ['wiki','reddit']),[])
        for r in rows:r['cols']=np.concatenate([172*n+np.random.default_rng([6301,e]).permutation(172)[:32] for n,e in enumerate(r['events'])]).tolist()
    jobs=[(phase,r,s) for r in rows for s in (([11,29,47] if phase in ('test','wide') else [11]) if r['dataset']=='wiki' else [0])]
    # Initialize native asset caches before fork on the read-only predictors.
    p.native.queries=p.wiki_index;p.assets();p.wiki_index();p.native.schedule()
    for seed in ({j[2] for j in jobs}-{0}):p.native.net_record(seed)
    with ProcessPoolExecutor(max_workers=min(int(os.environ.get('P3_WORKERS','8')),len(jobs))) as pool:list(pool.map(one,jobs))
if __name__=='__main__':run(sys.argv[1])
