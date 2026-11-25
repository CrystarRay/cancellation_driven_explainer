from hosts import *
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os,traceback
sys.path.insert(0,str(EXP/'project_p6b_full_sota_benchmark/source'))
from owen_b import BinaryOracle,Capacity,pub
from run_b import greedy
POL=Policy(**read(EXP/'project_p6_retained_state_search/locks/final.json')['policy'])
def owen(g,dim,cap=2048):
    # Dimension-dependent valuation only; call the hash-checked upstream solver.
    from unittest.mock import patch
    op=BinaryOracle(g,0,cap);start=time.perf_counter()
    with patch.object(pub,'FEATURES',dim):
        v=pub.Valuation(op,g.x,g.refs[0],g.events);env,wrapper,source=pub.author_components()
        class Inner(wrapper):
            def __call__(self,x,**kwargs):return super().__call__(x,nsamples=192,**kwargs)
        env={**env,'KernelExplainerWithNsamples':Inner};exec(source,env)
        sg=pub.SimpleNamespace(get_events=lambda:v.events);rv={e:torch.from_numpy(np.r_[1.,1.,row]) for e,row in zip(g.events,g.refs[0].reshape(-1,dim))}
        credit=[]
        try:
            for j,e in enumerate(g.events):
                np.random.seed(np.random.SeedSequence([58213,g.fn.query,j]).generate_state(1)[0])
                row=env['explain_event_monte_carlo'](v,0,0,1.,int(e),sg,sg,rv,True,8).values[0];assert np.isfinite(row).all() and np.all(row[:2]==0);credit.extend(row[2:])
        except Capacity:return None
        return np.array(credit)[g.cols]
def perm(g,dim):
    rng=np.random.default_rng([5519,g.fn.query,g.n]);order=np.concatenate([rng.permutation(np.flatnonzero(g.cols//dim==j)) for j in rng.permutation(len(g.events))]);x=g.refs[0].copy();prev=g.value(x[None])[0];credits=np.zeros(g.n)
    order=order[g.dx[0,g.cols[order]]!=0]
    for offset in range(0,len(order),12):
        seq=order[offset:offset+12];inputs=[]
        for j in seq:x[g.cols[j]]=g.x[g.cols[j]];inputs.append(x.copy())
        y=g.value(np.array(inputs));credits[seq]=np.diff(np.r_[prev,y]);prev=y[-1]
    assert abs(prev-g.y)<2e-5;return credits
def one(task):
    r,d,mode=task;h=HOST;tag=f'{h.ds}_{h.arch}_{h.seed}_{r["query"]}_{d}'
    folder=ROOT/'runs'/('expanded' if mode=='cost' else 'cost' if mode=='pilot' else mode)/tag;folder.mkdir(exist_ok=True,parents=True)
    if (folder/'completed.json').is_file():return
    now=time.perf_counter();g=game(h,r,d);setup=time.perf_counter()-now;dim=h.raw.shape[1];z=[];attrs={};attempts=[];masks={};traces={}
    def record(m,k,ss,credit,count,elapsed,trace=None):
        ss=np.sort(ss).astype(int);assert len(np.unique(ss))==len(ss)==k and min(ss)>=0 and max(ss)<d
        key=f'{m}.{k}';masks[key]=ss;attrs[key]=credit
        if trace is not None:traces[key]=trace
        z.append(dict(model=h.arch,dataset=h.ds,seed=h.seed,query=r['query'],window=r['window'],d=d,k=k,method=m,worlds=int(count[0]),back=int(count[2]),differentiated=int(count[3]),select_s=elapsed,context_s=setup))
    def measured(fn):
        start=time.perf_counter();cnt=g.counts();v=fn();return v,g.counts()-cnt,time.perf_counter()-start
    ks=[k for k in [4,8,16,32] if k<d];rankers={'low':['gradient','midpoint','ig','random','recency'],'singleton':['ablation'],'pilot':['owen','permutation'],'cost':['owen','permutation','structure'],'high':['owen_high'],'completion':['owen_complete']}[mode]
    for m in rankers:
        def rank():
            if m in ['owen','owen_high','owen_complete']:return owen(g,dim,32768 if m!='owen' else 2048)
            if m=='structure':
                nodes,edges,times=h.nd.get_temporal_neighbor(np.array([r['source'],r['destination']]),np.full(2,r['time']),10)
                older=h.nd.get_temporal_neighbor(nodes.ravel(),times.ravel(),10)[1]
                visits=np.r_[edges.ravel(),older.ravel()]
                return np.array([np.count_nonzero(visits==e) for e in g.events])[g.cols//dim]
            if m=='permutation':return perm(g,dim)
            if m=='random':return np.random.default_rng([79001,g.fn.query,d]).random(d)
            if m=='recency':return np.asarray([h.times.loc[g.events[col//dim]] for col in g.cols])
            return rel.b.credit(g,m)
        cr,acq,secs=measured(rank)
        attempts.append(dict(method=m,complete=cr is not None,worlds=int(acq[0]),seconds=secs))
        if cr is None:continue
        for k in ks:
            ss,counts,dt=measured(lambda:rel.p.top(abs(cr),k));record(m,k,ss,cr if m not in ('random','recency','structure') else [],acq+counts,secs+dt)
            if m in ['owen','owen_high','owen_complete','ig','gradient','permutation','ablation']:
                (ss,tr,_,credit),counts,dt=measured(lambda:rel.s.solve(g,k,rel.s.BASE,initial=cr));record(m+'_search',k,ss,credit,counts+acq,secs+dt,tr)
    if mode=='low':
        for k in ks:
            for m in ['P6','P2','P4','mask']:
                def select():
                    if m=='P6':return solve(g,k,POL)
                    return rel.run5.wrap(g,k,m)
                (ss,tr,info,credit),cnt,dur=measured(select);record(m,k,ss,credit,cnt,dur,tr)
                if m=='P6' and k==8 and r['window']<2:
                    (again,*_),_,repeat_s=measured(select);assert np.array_equal(again,ss)
                    g.refs[[1,2,3,4]]=g.refs[[3,4,1,2]];g.dx=g.x-g.refs
                    try:(other,*_),_,alt_s=measured(select)
                    finally:g.refs[[1,2,3,4]]=g.refs[[3,4,1,2]];g.dx=g.x-g.refs
                    attempts.append(dict(method='panel_stability',selected=other,jaccard=len(set(ss)&set(other))/len(set(ss)|set(other)),repeat_equal=True,warm_repeat_s=repeat_s,alternate_s=alt_s))
    if mode in ('pilot','cost','high') or (mode=='completion' and h.ds=='uci'):
        import run_b
        # Released greedy path has fixed target list; ensure the smallest UCI universe has legal targets.
        from unittest.mock import patch
        for reverse in ([False] if mode not in ('pilot','cost') else [False,True]):
            with patch.object(run_b,'K',ks):out,spent=greedy(g,reverse,131072 if mode not in ('pilot','cost') else 2048)
            m='forward_complete' if mode=='completion' else 'forward_high' if mode=='high' else ('backward' if reverse else 'forward');attempts.append(dict(method=m,k_reached=list(out),**spent))
            for k,(ss,cnt,dt,tr) in out.items():record(m,k,ss,[],cnt,dt,tr)
    # All selection is closed before attaching any withheld value.
    held=np.tile(g.x,(8,1));held[:,g.cols]=h.raw[np.ix_(r['withheld'],g.cols%dim)]
    g.refs=np.vstack([g.refs,held]);g.dx=g.x-g.refs;rr=[0,1,2,*range(25,33)]
    outcomes={}
    for row in z:
        key=f'{row["method"]}.{row["k"]}';mask=tuple(masks[key]);t=time.perf_counter()
        if mask not in outcomes:
            keep=g.evaluate([mask],rr)[0];remove=g.evaluate([mask],rr,False)[0]
            outcomes[mask]=(keep,remove,time.perf_counter()-t)
        keep,remove,vt=outcomes[mask];err=abs(keep-g.y);sup=(1 if g.y>=0 else -1)*(g.y-remove[:3])
        row.update(y=g.y,panel=err[:3].mean(),worst=err[:3].max(),unseen=err[3:].mean(),tail=np.sort(err[3:])[-2:].mean(),suppression=sup.mean(),absolute=abs(sup).mean(),verify_worlds=22,verify_s=vt,warm_s=row['select_s']+vt,online_s=setup+row['select_s']+vt,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    opts=list(outcomes);idx={v:i for i,v in enumerate(opts)}
    for row in z:row['index']=idx[tuple(masks[f'{row["method"]}.{row["k"]}'])]
    dump(folder/'selections.json',masks);dump(folder/'attempts.json',attempts);dump(folder/'traces.json',traces)
    np.savez_compressed(folder/'credits.npz',**attrs);np.savez_compressed(folder/'native.npz',events=g.events,cols=g.cols,x=g.x,refs=g.refs,ids=[*g.ids,*r['withheld']],y=g.y,keep=[outcomes[v][0] for v in opts],remove=[outcomes[v][1] for v in opts])
    pd.DataFrame(z).to_csv(folder/'metrics.csv',index=False);dump(folder/'completed.json',dict(elapsed=time.perf_counter()-now,mode=mode))
def run(ds,arch,seed,mode,workers):
    global HOST
    assert read(ROOT/f'tables/gate_{ds}_{arch}_{seed}.json')['passed']
    HOST=Host(ds,arch,seed);HOST.times=HOST.df.set_index('e_idx').ts
    records=[r for r in read(ROOT/f'configs/{ds}_cohort.json') if r['split']=='test']
    if mode in ('pilot','high'):records=records[:2]
    tasks=[(r,int(d),mode) for r in records for d in r['pools']]
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(one,tasks):pass
    print(ds,arch,seed,mode,len(tasks),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],int(sys.argv[5]))
