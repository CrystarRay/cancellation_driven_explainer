from search import *
from selection_p import run_search
from foundation import qualify
import argparse
BASELINES=['project_p','greedy6','static','refresh','gradient','midpoint','ig','owen','owen_search','ablation','s4']
def ranked(g,name):
    op=s4.Oracle(g.fn,g.cols);op.r=g.refs[0].copy()
    if name=='owen':credit=baseline('owen',op)
    elif name=='ablation':
        credit=np.zeros_like(g.x);credit[g.cols]=g.y-g.evaluate([[j] for j in range(g.n)],[0],False).ravel()
    elif name in ('midpoint','gradient','ig'):
        a,w=np.polynomial.legendre.leggauss(16) if name=='ig' else (np.array([0 if name=='midpoint' else 1]),np.array([2]))
        credit=(w@op.grad(op.r+(a[:,None]+1)/2*(g.x-op.r)))/2*(g.x-op.r)
    g.rows+=op.rows;g.calls+=op.forward_batches;g.reverse+=op.backwards;g.grows+=op.grad_rows
    return credit[g.cols]
def existing(g,k,m):
    grad=g.grad(g.x[None])[0];c=g.dx[:3,g.cols]*grad[g.cols]
    if m=='s4':
        op=s4.Oracle(g.fn,g.cols);op.r=g.refs[0];v=grad*(g.x-op.r);sel,trace=s4.search(op,v,k,'iter',11)
        g.rows+=op.rows;g.calls+=op.forward_batches
        return (np.array([np.flatnonzero(g.cols==i)[0] for i in sel]),trace,{},c[0])
    t=g.y-g.value(g.refs[:3])
    if m in ('refresh','project_p'):
        sel,tr=adaptive(g,c,t,k,'relinearize' if m=='refresh' else 'anchored',g.fn.query)
    else:sel,tr=run_search(g,c,t,k,'static' if m=='static' else 'greedy6',g.fn.query*31+k)
    return sel,tr,{},c[0]
def methods(phase):
    if phase=='refine':return {'B_challenger':replace(BASE,challenger=True)},[]
    if phase=='dev':return dict(CONFIG),['project_p','static','greedy6','refresh','gradient']
    lock=load('locks/'+{'combine':'combination','prune':'pruning','test':'freeze'}[phase]+'.json')
    return {n:Config(**v) for n,v in lock['configs'].items()},(BASELINES if phase=='test' else ['project_p'])
def one(rec,seed,phase):
    ds,q=rec['dataset'],rec['query'];folder=ROOT/f'runs/{phase}/{ds}_{q}_{seed}';folder.mkdir(exist_ok=True,parents=True)
    if (folder/'metrics.csv').exists():return
    t=time.perf_counter();g=game(rec,seed);g.fn.ref=torch.from_numpy(g.refs[0].copy());setup=time.perf_counter()-t
    qc=qualify(g);configs,bs=methods(phase);selection={};rows=[];traces={};credits={}
    previous={}
    for name in list(configs)+bs:
        alias=previous.get(configs.get(name)) if name in configs else None
        if alias:
            for k in BUDGETS:
                src=f"{alias}.{k}";dst=f"{name}.{k}";selection[dst]=selection[src];traces[dst]=traces[src];credits[dst]=credits[src]
                rows.append(dict(next(r for r in rows if r["method"]==alias and r["k"]==k),method=name))
            continue
        if name in configs:previous[configs[name]]=name
        shared=None
        for k in BUDGETS:
            tau=load('locks/floors.json')[ds][str(k)]
            t=time.perf_counter();before=g.counts()
            if name in configs:s,tr,aux,credit=solve(g,k,configs[name],tau)
            elif name=='owen_search':
                if shared is None:
                    bundle=[]
                    for ref in g.refs[:3]:
                        op=s4.Oracle(g.fn,g.cols);op.r=ref.copy();bundle.append(baseline('owen',op)[g.cols])
                        g.rows+=op.rows;g.calls+=op.forward_batches
                    shared=(np.array(bundle),g.counts()-before,time.perf_counter()-t)
                c,shared_counts,shared_time=shared
                before=g.counts();t=time.perf_counter()
                target=g.y-g.value(g.refs[:3]);s,tr=run_search(g,c,target,k,'static',g.fn.query*31+k);aux={};credit=c[0]
            elif name in ['gradient','midpoint','ablation','ig','owen']:
                if shared is None:
                    credit=ranked(g,name);shared=(credit,g.counts()-before,time.perf_counter()-t)
                credit=shared[0];s=top(abs(credit),k);tr=[];aux={}
            else:s,tr,aux,credit=existing(g,k,name)
            secs=time.perf_counter()-t;calls=g.counts()-before
            if name=='owen_search':calls=calls+shared_counts;secs+=shared_time
            elif shared is not None:calls=shared[1];secs=shared[2]
            assert len(set(s))==k and min(s)>=0 and max(s)<g.n
            tag=f'{name}.{k}';selection[tag]=list(map(int,s));traces[tag]=dict(trace=tr,details=aux);credits[tag]=credit
            rows.append(dict(dataset=ds,query=q,seed=seed,phase=phase,method=name,k=k,tau=tau,selection_worlds=int(calls[0]),batches=int(calls[1]),backwards=int(calls[2]),differentiated=int(calls[3]),seconds=secs,setup=setup,updates=g.fn.n_updates,commits=g.fn.n_commits))
    dump(folder/'selections.json',selection);dump(folder/'trajectory.json',traces);np.savez_compressed(folder/'attributions.npz',**credits)
    # Only after locking every selected mask, join the value-disjoint evaluation references.
    g.refs,g.ids=reference_rows(rec,g.x,True);g.dx=g.x-g.refs
    rr=[0,1,2]+list(range(25,33));keys=list(dict.fromkeys(tuple(sorted(v)) for v in selection.values()))
    ids={m:i for i,m in enumerate(keys)}
    t=time.perf_counter();keep=g.evaluate(keys,rr);remove=g.evaluate(keys,rr,False);vt=time.perf_counter()-t
    sep=np.linalg.norm(g.refs[25:,None,g.cols]-g.refs[None,:25,g.cols],axis=-1)
    assert sep.min()>0 and len(set(g.ids[1:]))==32
    np.savez_compressed(folder/'native.npz',masks=np.array([np.isin(np.arange(g.n),m) for m in keys]),keep=keep,remove=remove,refs=g.refs,ref_ids=g.ids,x=g.x,cols=g.cols,events=g.events,y=g.y)
    sign=1 if g.y>=0 else -1
    for row in rows:
        index=ids[tuple(sorted(selection[f"{row['method']}.{row['k']}"]))];err=abs(keep[index]-g.y);delta=g.y-remove[index];sup=sign*delta
        row.update(mask_index=index,in_mean=err[:3].mean(),in_worst=err[:3].max(),out_mean=err[3:].mean(),out_worst=err[3:].max(),tail90=np.quantile(err[3:],.9),
            suppression=sup[:3].mean(),minsup=sup[:3].min(),absolute=abs(delta[:3]).mean(),signed_logit=delta[:3].mean(),out_suppression=sup[3:].mean(),feasible=int(sup[:3].min()>=row['tau']),
            verification_worlds=22,verify_s=vt/len(keys),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(folder/'qualification.json',dict(**qc,min_ref_separation=sep.min(),mean_ref_separation=sep.mean(),mean_replacement=np.linalg.norm(g.dx[25:,g.cols],axis=1).mean(),unique_masks=len(keys),actual_verification_worlds=len(keys)*22,verify_seconds=vt))
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False);print(phase,ds,q,seed,flush=True)
def run(phase,ds,seed,part=0,parts=1):
    for rec in [r for r in queries() if r['split']==('dev' if phase=='refine' else phase) and r['dataset']==ds][part::parts]:one(rec,seed,phase)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
