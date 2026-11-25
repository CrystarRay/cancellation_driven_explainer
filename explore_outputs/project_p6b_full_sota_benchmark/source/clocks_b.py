"""Fresh timing of frozen archived selections; cold serving on individual example jobs."""
from run_b import *
import subprocess

def clocks(job):
    r,sd,d,ph=job;q=r['query'];ds=r['dataset'];folder=OUT/f'runs/{ph}/{ds}_{q}_{sd}_{d}'
    out=folder/'clocks.csv'
    if out.exists():return
    h=pd.read_csv(P6/f'census/{ds}_{q}.csv.gz',usecols=['event','paths','timestamp'],dtype={'paths':str}).set_index('event')
    start=time.perf_counter();g=game(r,sd,d);setup=time.perf_counter()-start
    root=P6/f'runs/test/{ds}_{q}_{sd}_{d}';sel=read(root/'selections.json');rr=[]
    policy=Policy(**orig.get('locks/final.json')['policy'])
    for k in K:
        for m in ['P6','P2','P4','ordinary','gradient','ig','random_top','recency','structural']:
            a=time.perf_counter();co=g.counts()
            if m in ['random_top','recency','structural']:
                tie=np.random.default_rng([73018,q,d]).permutation(d);ev=np.asarray(g.events)[g.cols[tie]//172]
                if m=='recency':tie=tie[np.argsort(-h.loc[ev].timestamp.to_numpy(),kind='stable')]
                if m=='structural':tie=tie[np.argsort(-np.asarray([int(v) for v in h.loc[ev,'paths']],dtype=object),kind='stable')]
                ss=tie[:k]
            elif m=='P6':ss=solve(g,k,policy)[0]
            else:ss=acquire(g,k,m)[0]
            sec=time.perf_counter()-a;cnt=g.counts()-co
            if m+'.'+str(k) in sel:assert sorted(ss)==sorted(sel[m+'.'+str(k)])
            rr.append(dict(dataset=ds,query=q,seed=sd,d=d,k=k,method=m,clock_s=sec,clock_setup=setup,worlds=cnt[0],back=cnt[2],indices=','.join(map(str,ss))))
    pd.DataFrame(rr).to_csv(out,index=False)

def cold(ds,m,path):
    init();r=next(r for r in rows('main') if r['dataset']==ds);sd=11 if ds=='wiki' else 0;d=576;k=4
    st=time.perf_counter();g=game(r,sd,d);setup=time.perf_counter()-st
    out=[]
    for it in range(2):
        if it:g=game(r,sd,d)
        tm=time.perf_counter();co=g.counts()
        if m=='P6':ss=solve(g,k,Policy(**orig.get('locks/final.json')['policy']))[0]
        elif m in ['P2','P4','ordinary','ig','gradient']:ss=acquire(g,k,m)[0]
        elif m=='mask':ss=b.prior(g,k,'mask')[0]
        else:
            wrap=m.startswith('wrap_');mm=m.removeprefix('wrap_')
            if mm=='author8':a=author(g)[0]
            elif mm=='perm2':a=np.mean([v[0] for v in permutation(g,0,2)],0)
            else:a=b.credit(g,mm)
            ss=s.solve(g,k,s.BASE,initial=a)[0] if wrap else p.top(abs(a),k)
        sec=time.perf_counter()-tm;cnt=g.counts()-co
        keep,rem,vt=orig.native_verify(g,[ss])
        out.append(dict(dataset=ds,query=r['query'],seed=sd,d=d,k=k,method=m,repeat=it,setup_s=setup,select_s=sec,verify_s=vt,worlds=cnt[0],back=cnt[2],peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**c.stats(g.y,keep[0],rem[0])))
        if it==0:save(path,out)
    save(str(path)+'.twice',out)

def spawn(job):
    ds,m=job;path=OUT/f'tables/clock_{ds}_{m}.json';st=time.perf_counter()
    proc=subprocess.Popen([sys.executable,__file__,'one',ds,m,str(path)],stdout=subprocess.DEVNULL)
    while not path.exists():
        if proc.poll() is not None:raise RuntimeError((proc.returncode,path))
        time.sleep(.02)
    first=time.perf_counter()-st;assert proc.wait()==0
    a=read(str(path)+'.twice')
    for row in a:row['process_to_first_s']=first
    return a

if __name__=='__main__':
    if sys.argv[1]=='one':cold(*sys.argv[2:])
    elif sys.argv[1]=='main':
        init()
        for seed in [11,29,47]:p.native.net_record(seed)
        with ProcessPoolExecutor(24) as ex:list(ex.map(clocks,jobs('main')))
    else:
        from concurrent.futures import ThreadPoolExecutor
        if (OUT/'tables/isolated_clocks.csv').exists():sys.exit(0)
        if any((OUT/'tables').glob('clock_*.json')):raise FileExistsError('Use a clean timing output directory for a new process-clock run')
        ms=['P6','P2','P4','ordinary','gradient','midpoint','ig','ablation','kernel','mask','author8','perm2','wrap_author8','wrap_ig','wrap_gradient','wrap_ablation']
        with ThreadPoolExecutor(4) as ex:a=sum(ex.map(spawn,[(ds,m) for ds in DS for m in ms]),[])
        pd.DataFrame(a).to_csv(OUT/'tables/isolated_clocks.csv',index=False)
