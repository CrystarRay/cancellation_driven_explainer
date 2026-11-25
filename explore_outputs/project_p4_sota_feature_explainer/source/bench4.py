"""Native competitors and fixed-cardinality oracle, isolated from the selector."""
from core4 import *
RANKS=['gradient','midpoint','ig','owen','kernel','ablation']
def credit(g,method,ri=0):
    if method=='ablation':return g.y-g.evaluate([[i] for i in range(g.n)],[ri],False).ravel()
    op=p.s4.Oracle(g.fn,g.cols);op.r=g.refs[ri].copy()
    if method in ['owen','kernel']:v=p.baseline('owen' if method=='owen' else 'kernelshap',op)
    else:
        a,w=np.polynomial.legendre.leggauss(16) if method=='ig' else (np.array([0 if method=='midpoint' else 1]),np.array([2.]))
        v=(w@op.grad(op.r+(a[:,None]+1)/2*(g.x-op.r)))/2*(g.x-op.r)
    g.rows+=op.rows;g.calls+=op.forward_batches;g.reverse+=op.backwards;g.grows+=op.grad_rows
    return np.asarray(v)[g.cols]
def prior(g,k,name):
    if name=='P3':return solver3.search(g,k,solver3.Policy(**c3.read('locks/freeze.json')['variants']['P3']))
    if name in ['P2','mask']:
        cfg=run3.P2CFG if name=='P2' else old.CONFIG['D_mask']
        return old.solve(g,k,cfg,c3.floor(g.rec['dataset']))
    return c3.existing(g,k,{'P':'project_p','refresh':'refresh'}[name])
def greedy_path(g,budgets,reverse):
    """Exact native greedy path with the registered mean panel objective."""
    s=set(range(g.n)) if reverse else set();result={};tr=[];t=time.perf_counter();start=g.counts().copy()
    while len(s)!=(min(budgets) if reverse else max(budgets)):
        edits=sorted(s if reverse else set(range(g.n))-s)
        candidates=[sorted(s^{i}) for i in edits];world=g.points(candidates,[0,1,2]);unique,inv=np.unique(world,axis=0,return_inverse=True);y=g.value(unique)[inv].reshape(-1,3);loss=abs(g.y-y).mean(1);best=int(loss.argmin())
        s=set(candidates[best]);tr.append(dict(k=len(s),edit=edits[best],keep=y[best],error=loss[best]))
        if len(s) in budgets:result[len(s)]=(sorted(s),tr.copy(),g.counts()-start,time.perf_counter()-t)
    return result
def make_oracle(g,ks,folder):
    start=time.perf_counter();initial=g.counts();rr=add_withheld(g)
    sets=[s for k in ks for s in combinations(range(g.n),k)]
    def tag(s):return sum(1<<int(i) for i in s)
    masks=np.array([tag(s) for s in sets]);allt=(1<<g.n)-1
    required=sorted(set(masks)|{allt^m for m in masks});u={v:i for i,v in enumerate(required)}
    scores=g.evaluate([[i for i in range(g.n) if v>>i&1] for v in required],rr)
    yl=scores[[u[m] for m in masks]];yr=scores[[u[allt^m] for m in masks]];err=abs(g.y-yl[:,:3]).mean(1);sup=(1 if g.y>=0 else -1)*(g.y-yr[:,:3]).mean(1)
    metrics=[];fronts=[]
    for k in ks:
        idx=np.array([i for i,m in enumerate(sets) if len(m)==k]);order=idx[np.lexsort((-sup[idx],err[idx]))]
        peak=-np.inf
        for j in order:
            if sup[j]>peak:fronts.append(dict(k=k,mask=int(masks[j]),error=err[j],suppression=sup[j]));peak=sup[j]
        best=order[0];unseen=abs(g.y-yl[idx,3:]).mean(1);us=idx[unseen.argmin()]
        maxidx=idx[sup[idx].argmax()]
        metrics.append(dict(k=k,size=len(idx),opt_mask=int(masks[best]),opt_addresses=[[int(g.events[g.cols[i]//172]),int(g.cols[i]%172)] for i in sets[best]],minimum=err[best],median= np.median(err[idx]),opt_unseen=unseen.min(),unseen_at_panel_opt=abs(g.y-yl[best,3:]).mean(),suppression_at_opt=sup[best],max_suppression=sup[maxidx],error_at_max_suppression=err[maxidx],panel_error_at_unseen_opt=err[us]))
    np.savez_compressed(folder/'oracle.npz',masks=masks,keep=yl,remove=yr,refs=g.refs,ids=g.ids,cols=g.cols,events=g.events,x=g.x,y=g.y)
    save(folder/'oracle.json',dict(rows=metrics,pareto=fronts,seconds=time.perf_counter()-start,counts=g.counts()-initial,refs=rr))
def initial_exact():
    from concurrent.futures import ProcessPoolExecutor
    jobs=[(r,11 if r['dataset']=='wiki' else 0,d) for ds in ['wiki','reddit'] for ix,r in enumerate([r for r in read('COHORT_MANIFEST.json') if r['dataset']==ds and r['split']=='dev'][:2]) for d in ([8,10] if ix==0 else [8])]
    with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(initial_one,jobs))
    allrows=pd.concat([pd.read_csv(f) for f in (OUT/'runs/exact_initial').glob('*/regret.csv')]);table('initial_regret.csv',allrows)
    node('G1','ADVANCE','Exact attainable panel error leaves room for search or cost improvements.',f'Enumerated {len(jobs)} structural games, two cardinalities each. Mean P2 regret {allrows[allrows.method=="P2"].regret.mean():.6g}.','bounded six-family comparison',metrics='tables/initial_regret.csv')
def initial_one(job):
    rec,seed,d=job;folder=OUT/f"runs/exact_initial/{rec['dataset']}_{rec['query']}_{seed}_{d}";folder.mkdir(parents=True,exist_ok=True)
    g=game(rec,seed,d);ks=(2,4) if d==8 else (3,5);saved={};rows=[]
    for name in ['gradient','owen','P','P2','P3','greedy','backward']:
        path=greedy_path(g,ks,name=='backward') if name in ['greedy','backward'] else {}
        for k in ks:
            before=g.counts();start=time.perf_counter()
            if path:s,_,cnt,secs=path[k]
            elif name in RANKS:s=p.top(abs(credit(g,name)),k)
            else:s,*_=prior(g,k,name)
            if not path:cnt=g.counts()-before;secs=time.perf_counter()-start
            saved[name,k]=sum(1<<int(i) for i in s);rows.append(dict(dataset=rec['dataset'],query=g.fn.query,d=d,k=k,method=name,selected=saved[name,k],worlds=cnt[0],seconds=secs))
    make_oracle(g,ks,folder);z=np.load(folder/'oracle.npz');o=read(folder/'oracle.json')
    for row in rows:
        j=np.flatnonzero(z['masks']==row['selected'])[0];item=next(q for q in o['rows'] if q['k']==row['k']);row.update(error=abs(g.y-z['keep'][j,:3]).mean(),optimum=item['minimum']);row['regret']=row['error']-row['optimum']
    pd.DataFrame(rows).to_csv(folder/'regret.csv',index=False)
if __name__=='__main__':initial_exact()
