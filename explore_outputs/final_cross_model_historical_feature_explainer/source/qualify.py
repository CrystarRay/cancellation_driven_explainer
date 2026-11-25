from hosts import *
def quality(h):
    df=h.df;results={}
    for phase,z in zip(['val','test'],parts(df)[1:]):
        rng=np.random.default_rng(7830 if phase=='val' else 7831);pool=np.unique(parts(df)[0].i);pos=[];neg=[];ids=[]
        choose=z.iloc[np.linspace(0,len(z)-1,256,dtype=int)];dests=negative(rng,pool,choose.i.to_numpy())
        for row,dst in zip(choose.itertuples(),dests):
            r=dict(query=row.e_idx,source=row.u,destination=row.i,time=row.ts)
            pos.append(h.score(r));neg.append(h.score(r,dst));ids.append(row.e_idx)
        results[phase]=metrics(ids,pos,neg);results[phase]['negative_destinations']=dests
    return results
def check(h,r,d):
    g=game(h,r,d);ids=[0,1,2];factual=g.value(g.x[None])[0];err=[];t=time.perf_counter()
    for inp in (g.refs[0],g.points([range(4)],[1])[0],g.points([range(4)],[2],False)[0]):
        if h.ds=='wiki' and h.arch=='TGN':diff=rel.c.nativecheck(g,inp)
        else:diff=abs(g.fn.original(torch.tensor(inp))-g.value(inp[None])[0])
        err.append(float(diff))
    grad=g.grad(g.refs[:1])[0];v=np.zeros_like(grad);v[g.cols]=np.random.default_rng(1741).normal(size=d);v/=np.linalg.norm(v)
    eps=[.1,.03,.01] if h.arch=='TGAT' or h.ds=='reddit' else [.001,.0001,.00001]
    fd=[float(np.diff(g.value(np.stack([g.refs[0]-e*v,g.refs[0]+e*v])))[0]/(2*e)) for e in eps]
    slope=float(v@grad);dtype='double' if h.arch=='TGN' and h.ds!='reddit' else 'float';tol=2e-8 if dtype=='double' else 2e-5
    ep=max(abs(g.evaluate([np.arange(d)],ids)[0]-g.y).max(),abs(g.evaluate([[]],ids)[0]-g.value(g.refs[:3])).max())
    return dict(d=d,query=r['query'],factual=g.y,factual_error=abs(factual-g.y),contrast=max(abs(g.value(g.refs[:3])-g.y)),cold_errors=err,endpoint=ep,eps=eps,fd=fd,analytic=slope,
        passed=max(abs(factual-g.y),*err,ep)<tol and min(abs(np.array(fd)-slope))<max(tol*100,2e-7),seconds=time.perf_counter()-t)
def run(ds,arch,seed):
    h=Host(ds,arch,seed);q=quality(h);tag=f'{ds}_{arch}_{seed}';p=checkpoint(ds,arch) if not(ds=='wiki' and arch=='TGN') else Path(h.native.net_record(seed)[1]['path'])
    q.update(dataset=ds,arch=arch,seed=seed,sha=sha(p),path=str(p),prep_s=h.prep)
    dump(ROOT/f'tables/quality_{tag}.json',q)
    r=read(ROOT/f'configs/{ds}_cohort.json')[0];checks=[check(h,r,int(d)) for d in [next(iter(r['pools'])),list(r['pools'])[-1]]]
    dump(ROOT/f'tables/gate_{tag}.json',dict(checks=checks,passed=q['test']['auc']>.55 and q['test']['ap']>.55 and all(a['passed'] for a in checks) and max(a['contrast'] for a in checks)>1e-5))
    print(tag,q['test']['auc'],q['test']['ap'],checks,flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
