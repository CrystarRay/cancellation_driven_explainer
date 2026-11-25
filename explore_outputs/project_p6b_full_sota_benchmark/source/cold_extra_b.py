"""Independent process serving profiles for the remaining completed method families."""
from run_b import *
import run_b,subprocess
def select(g,m,k):
    if m=='IG3_exchange':return solve(g,k,Policy(**orig.get('locks/test.json')['methods'][m]))[0]
    if m=='signed_balance':
        signed=g.grad(g.x[None])[0,g.cols]*g.dx[:3,g.cols]
        return p.descend(p.top(abs(signed[0]),k),signed,signed.sum(1))
    if m in ['random_top','recency','structural']:
        tie=np.random.default_rng([73018,g.fn.query,g.n]).permutation(g.n)
        if m!='random_top':
            ds=g.rec['dataset'];h=pd.read_csv(P6/f'census/{ds}_{g.fn.query}.csv.gz',dtype={'paths':str}).set_index('event')
            es=np.asarray(g.events)[g.cols[tie]//172]
            key=h.loc[es,'timestamp'].to_numpy() if m=='recency' else np.asarray([int(v) for v in h.loc[es,'paths']],dtype=object)
            tie=tie[np.argsort(-key,kind='stable')]
        return tie[:k]
    if m=='forward':
        prior=run_b.K;run_b.K=[k]
        try:return greedy(g,False,65536)[0][k][0]
        finally:run_b.K=prior
    if m=='perm_guided':
        slopes=np.zeros((25,g.n))
        for i in range(3):slopes[i]=np.mean([a[0] for a in permutation(g,i,2)],0)
        return s.solve(g,k,s.BASE,slopes=slopes)[0]
    method=m.removeprefix('wrap_');panel=method.startswith('panel_');method=method.removeprefix('panel_')
    if panel and method=='gradient':v=(g.grad(g.x[None])[0,g.cols]*g.dx[:3,g.cols]).mean(0)
    else:
        a=[]
        for i in range(3 if panel else 1):
            if method=='author8':score=author(g,ri=i)[0]
            elif method.startswith('perm'):score=np.mean([p0[0] for p0 in permutation(g,i,int(method[4:]))],0)
            elif method=='ig64':
                x,w=np.polynomial.legendre.leggauss(64);score=((w@g.grad(g.refs[i]+((x+1)/2)[:,None]*g.dx[i]))/2*g.dx[i])[g.cols]
            else:score=b.credit(g,method,i)
            a.append(score)
        v=np.mean(a,0)
    return s.solve(g,k,s.BASE,initial=v)[0] if m.startswith('wrap_') else p.top(abs(v),k)
def once(ds,m,path):
    init();r=next(x for x in rows('main') if x['dataset']==ds);sd=11 if ds=='wiki' else 0
    out=[]
    for i in range(2):
        st=time.perf_counter();g=game(r,sd,576);setup=time.perf_counter()-st
        st=time.perf_counter();co=g.counts();ss=select(g,m,4);sec=time.perf_counter()-st;ct=g.counts()-co
        keep,rem,vt=orig.native_verify(g,[ss]);out.append(dict(dataset=ds,query=r['query'],seed=sd,d=576,k=4,method=m,repeat=i,setup_s=setup,select_s=sec,verify_s=vt,worlds=ct[0],back=ct[2],peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**c.stats(g.y,keep[0],rem[0])))
        if i==0:save(path,out)
    save(str(path)+'.twice',out)
def worker(tup):
    ds,m=tup;file=OUT/f'tables/cold_extra_{ds}_{m}.json';t=time.perf_counter();proc=subprocess.Popen([sys.executable,__file__,ds,m,str(file)])
    while not file.exists():
        if proc.poll() is not None:raise RuntimeError((ds,m,proc.returncode))
        time.sleep(.02)
    first=time.perf_counter()-t;assert proc.wait()==0
    return [dict(v,process_to_first_s=first) for v in read(str(file)+'.twice')]
if __name__=='__main__':
    if len(sys.argv)>1:once(*sys.argv[1:])
    else:
        from concurrent.futures import ThreadPoolExecutor
        if (OUT/'tables/extra_isolated_clocks.csv').exists():sys.exit(0)
        if any((OUT/'tables').glob('cold_extra_*.json')):raise FileExistsError('Use a clean directory for an additional process-clock run')
        methods=['forward','random_top','recency','structural','IG3_exchange','signed_balance','wrap_midpoint','ig64','wrap_ig64','perm1','perm4','wrap_perm1','wrap_perm2','wrap_perm4','perm_guided']
        methods+=['panel_'+m for m in ['gradient','midpoint','ig','ablation','author8']]+['wrap_panel_'+m for m in ['gradient','midpoint','ig','ablation','author8']]
        with ThreadPoolExecutor(8) as ex:a=sum(ex.map(worker,[(ds,m) for ds in DS for m in methods]),[])
        pd.DataFrame(a).to_csv(OUT/'tables/extra_isolated_clocks.csv',index=False)
