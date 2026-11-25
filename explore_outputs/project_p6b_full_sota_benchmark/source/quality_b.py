"""Independent endpoint tests, solver resource ladder and repeatability."""
from owen_b import *
from itertools import cycle,permutations

def task(job):
    ds,d=job
    r=next(v for v in orig.get('locks/cohorts.json') if v['split']=='dev' and v['dataset']==ds)
    g=game(r,11 if ds=='wiki' else 0,d)
    out=[];vectors={}
    def log(m,**kw):out.append(dict(dataset=ds,query=r['query'],d=d,method=m,**kw))
    for outer,inner in [(8,192),(550,96)]:
        v,ct,t,meta=author(g,outer,inner)
        if v is not None:vectors['author'+str(outer)]=v
        log('author',seconds=t,**meta)
    if d in (576,1152):
        v,ct,t,meta=author(g,8,192,seed=58214)
        if v is not None:vectors['repeat_author8']=v
        log('author-repeat',seconds=t,**meta)
    delta=g.y-g.value(g.refs[:1])[0];dx=g.dx[0];prev=None
    for n in (4,8,16,32):
        st=time.perf_counter();before=g.counts();a,w=np.polynomial.legendre.leggauss(n)
        v=(w@g.grad(g.refs[0]+((a+1)/2)[:,None]*dx))/2*dx
        log('IG',steps=n,worlds=(g.counts()-before)[0],back=(g.counts()-before)[2],seconds=time.perf_counter()-st,completeness=abs(delta-v.sum()),delta=delta,change=np.nan if prev is None else abs(prev-v).sum())
        vectors['ig'+str(n)]=v[g.cols];prev=v
    if d in (72,1152):
        for n in (160,512):
            for seed in (58213,58214):
                op=BinaryOracle(g,0,4096);np.random.seed(seed);start=time.perf_counter()
                sh=pub.shap.KernelExplainer(op.val,g.refs[:1])
                v=sh.shap_values(g.x[None],nsamples=n,l1_reg=False,silent=True)[0,g.cols]
                vectors[f'kernel{n}_{seed}']=v
                log('kernel',steps=n,seed=seed,worlds=op.used,seconds=time.perf_counter()-start,completeness=abs(delta-v.sum()))
        direction=np.zeros_like(g.x);direction[g.cols]=np.random.default_rng(9001).normal(size=d);direction/=np.linalg.norm(direction)
        for name,point in [('factual',g.x),('retained',g.points([range(8)],[0])[0])]:
            deriv=g.grad(point[None])[0]@direction
            err=[]
            for eps in ([1e-3,1e-4,1e-5] if ds=='wiki' else [.1,.03,.01]):
                hi,lo=g.value(np.stack([point+eps*direction,point-eps*direction]));fd=(hi-lo)/(2*eps);err.append(abs(fd-deriv))
                log('direction',state=name,eps=eps,analytic=deriv,finite=fd,error=err[-1])
            assert min(err)<(2e-6 if ds=='wiki' else 3e-4)
    np.savez_compressed(OUT/f'tables/probes_{ds}_{d}.npz',**vectors)
    pd.DataFrame(out).to_csv(OUT/f'tables/probes_{ds}_{d}.csv',index=False)

def exact(ds):
    r=next(v for v in orig.get('locks/cohorts.json') if v['split']=='dev' and v['dataset']==ds)
    data=np.load(OUT/f'tables/exact_{ds}.npz')
    g=game(r,11 if ds=='wiki' else 0,8,dict(events=list(data['events']),cols=list(data['cols'])))
    op=BinaryOracle(g,0,256);val=pub.Valuation(op,g.x,g.refs[0],g.events);func,wrapper,code=pub.author_components()
    orders=cycle(permutations(sorted(g.events)))
    class Namespace:
        def __getattr__(self,k):return getattr(np,k)
        random=pub.SimpleNamespace(permutation=lambda v:np.array(next(orders)))
    class Full(wrapper):
        def __call__(self,X,**kw):return super().__call__(X,nsamples=254,**kw)
    namespace={**func,'np':Namespace(),'KernelExplainerWithNsamples':Full};exec(code,namespace)
    sg=pub.SimpleNamespace(get_events=lambda:val.events);refs={e:torch.from_numpy(np.r_[1.,1.,v]) for e,v in zip(g.events,g.refs[0].reshape(-1,172))}
    a=np.concatenate([namespace['explain_event_monte_carlo'](val,0,0,1.,int(e),sg,sg,refs,True,6).values[0][2:] for e in g.events])[g.cols]
    err=max(abs(a-data['exact']));print(ds,'exhaustive deviation',err,flush=True);assert err<(1e-8 if ds=='wiki' else 2e-5)
    return dict(dataset=ds,query=r['query'],max_error=err,worlds=op.used,exact=data['exact'],author_all_orders=a)

if __name__=='__main__':
    init();save('tables/author_exhaustive_orders.json',[exact(ds) for ds in DS])
    with ProcessPoolExecutor(10) as ex:list(ex.map(task,[(ds,d) for ds in DS for d in [72,144,288,576,1152]]))
