from methods import *
import argparse
from numpy.polynomial.legendre import leggauss
def baseline(name,op):
    p={'events':op.fn.events,'query':op.fn.query}
    if name=='owen':
        val=published.Valuation(op,op.x,op.r,p['events']);funcs,wrapper,code=published.author_components()
        class Cap(wrapper):
            def __call__(self,X,**kwargs):return super().__call__(X,nsamples=96,**kwargs)
        ns={**funcs,'KernelExplainerWithNsamples':Cap};exec(code,ns)
        sg=published.SimpleNamespace(get_events=lambda:val.events)
        refs={e:torch.from_numpy(np.r_[1.,1.,row]) for e,row in zip(val.events,op.r.reshape(-1,172))}
        ans=[]
        for i,e in enumerate(val.events):
            np.random.seed(np.random.SeedSequence([58213,int(p['query']),i]).generate_state(1)[0])
            a=ns['explain_event_monte_carlo'](val,0,0,1.,int(e),sg,sg,refs,True,550).values[0]
            assert np.all(a[:2]==0);ans.extend(a[2:])
        return np.array(ans)
    if name=='kernelshap':
        np.random.seed(int(op.fn.query))
        return published.shap.KernelExplainer(op.val,op.r[None],link='identity').shap_values(op.x[None],nsamples=160,silent=True,l1_reg=False)[0]
    return attributes(name,op,p,op.fn.seed,16)
def run(query,seed,split):
    out=ROOT/'runs'/split/f'{query}_{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').exists():return
    if split=='test':assert (ROOT/'locks/method.json').exists()
    ev,cols=panel(query)
    begin=time.perf_counter();fn=CutRows(seed,query,ev);construction=time.perf_counter()-begin
    op=Oracle(fn,cols);x,ref=op.x,op.r;dx=x-ref
    audit={'query':query,'seed':seed,'events':ev,'build_s':construction,'updates':fn.n_updates,'commits':fn.n_commits}
    scores={};times={};raw={};start=time.perf_counter()
    audit['parity']=abs(float(op.forward(x[None])[0])-fn.native)
    g=op.grad(x)[0];u=np.random.default_rng(query).normal(size=len(cols));u/=np.linalg.norm(u)
    delta=np.zeros_like(x);delta[cols]=u*1e-5
    pair=op.forward(np.stack([x+delta,x-delta]));audit['fd_error']=abs((pair[0]-pair[1])/2e-5-g[cols]@u)
    assert audit['parity']<1e-8 and audit['fd_error']<2e-5
    tick=time.perf_counter();cuts,au=backtrack(fn);audit.update(au)
    assert np.max(abs(g-cuts['full']))<1e-9 and au['identity_error']<1e-9
    ct=time.perf_counter()-tick
    for name,v in cuts.items():
        scores['A_'+name]=v*dx;times['A_'+name]=[ct,1,1+int(bool(fn.cut))*6] # full diagnostic bundle timing
    for method in ['observed','midpoint','ig','singletons','agop','kernelshap','owen']:
        o=Oracle(fn,cols);tick=time.perf_counter();a=baseline(method,o);name='fex4_secant' if method=='agop' else method
        assert np.isfinite(a).all()
        scores[name]=a;times[name]=[time.perf_counter()-tick,o.rows,o.backwards]
    if split=='dev':
        ig32=attributes('ig',op,{'query':query,'events':ev},seed,32)
        audit['ig_doubling_l1']=sum(abs(ig32-scores['ig']))/max(sum(abs(ig32)),1e-12)
    endpoints=op.forward(np.stack([x,ref]));audit['ig_completeness_abs']=abs(scores['ig'].sum()-np.diff(endpoints)[0]*-1)
    bases,en,mu=geometry(seed)
    for geom in GEOMS:
        tick=time.perf_counter();scores['B_'+geom]=projected(op,g,geom);times['B_'+geom]=[time.perf_counter()-tick+times['observed'][0],1,1]
        tick=time.perf_counter();scores['D_'+geom]=np.tile(mu,2)*dx;times['D_'+geom]=[time.perf_counter()-tick,0,0]
    scores['random']=np.random.default_rng(query).normal(size=len(x))*np.sign(dx)
    times['random']=[0.,0,0]
    selected={};traces={};searchcost={};groupstats=[]
    for k in BUDGETS:
        for name,c in list(scores.items()):
            s=cols[order(abs(c[cols]))[:k]];selected[name,k]=s
            if name.startswith(('B_','D_')) or name in ['random','midpoint','singletons']:
                priority=None
                if name.startswith('D_') and name!='D_none':
                    priority=np.linalg.norm(moments(op,name[2:]),axis=-1).ravel()
                    selected[name,k]=cols[order(priority[cols])[:k]]
                for mode in (['iter','oneshot'] if name.startswith('B_') else ['iter']):
                    key=name+'_'+mode;o=Oracle(fn,cols);tick=time.perf_counter()
                    winner,trace=search(o,c,k,'random' if name=='random' else mode,seed,priority=priority)
                    searchcost[key,k]=[time.perf_counter()-tick,o.rows,o.backwards]
                    selected[key,k]=winner;traces[key,k]=trace
        for geom in GEOMS[:-1]:
            tick=time.perf_counter();key='C_'+geom
            selected[key,k]=group_greedy(op,k,geom,cols)
            searchcost[key,k]=[time.perf_counter()-tick,0,0]
        # Prespecified within- and cross-event groups diagnose additivity regardless of proposal quality.
        for tag,s in [('cross',np.r_[cols[:k//2],cols[32:32+k//2]]),('within',cols[:k])]:
            yy=op.forward(masks(op,[s]))[0];groupstats.append(dict(k=k,scope=tag,group=list(map(int,s)),effect=fn.native-yy,singleton_sum=float(scores['singletons'][s].sum())))
    save(out/'search.json',{str(key):v for key,v in traces.items()})
    save(out/'selections.json',{str(key):list(map(int,s)) for key,s in selected.items()})
    np.savez_compressed(out/'credits.npz',columns=cols,x=x,reference=ref,events=ev,**scores)
    save(out/'seal.json',{f:sha(out/f) for f in ['search.json','selections.json','credits.npz']})
    rows=[];o=Oracle(fn,cols,memo=False)
    # Re-evaluate the union of locked winners in a fresh forward batch, sharing identical validation requests only.
    keys=list(dict.fromkeys(tuple(sorted(s)) for s in selected.values()))
    tick=time.perf_counter();rm=o.forward(masks(o,keys));ke=o.forward(masks(o,keys,True));eval_time=time.perf_counter()-tick
    where={s:i for i,s in enumerate(keys)}
    for (name,k),s in selected.items():
        s=np.asarray(s,dtype=int)
        i=where[tuple(sorted(s))];parent=name.removesuffix('_iter').removesuffix('_oneshot')
        if parent.startswith('C_'):c=scores['D_'+parent[2:]];basecost=[0.,0,0]
        else:c=scores[parent];basecost=times[parent]
        extra=searchcost.get((name,k),[0.,0,0]);sec,n,b=np.add(basecost,extra)
        effect=fn.native-rm[i];ss=scores['singletons'][s];material=abs(ss)>1e-8
        rows.append(dict(seed=seed,query=query,k=k,method=name,effect=effect,removal=abs(effect),retention=abs(fn.native-ke[i]),logit_removed=rm[i],logit_retained=ke[i],credit_sum=c[s].sum(),singleton_sum=ss.sum(),signed_accuracy=np.mean(np.sign(c[s][material])==np.sign(ss[material])) if any(material) else np.nan,slot0_share=np.mean(s<172),seconds=sec,forwards=n,backwards=b,verification_seconds=eval_time/len(keys)))
    pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
    save(out/'group_checks.json',groupstats)
    audit.update(total_s=time.perf_counter()-begin,verify_rows=o.rows,verify_s=eval_time,baseline_logit=fn.native,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checkpoint=native.net_record(seed)[1]['sha256'])
    save(out/'done.json',audit);print(split,seed,query,round(audit['total_s'],2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('seed',type=int);args=p.parse_args()
    for q in registry().query('split==@args.split').index:run(int(q),args.seed,args.split)
