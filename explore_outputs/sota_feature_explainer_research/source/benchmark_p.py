from selection_p import *
import argparse
def do(q,s,split,game=None,folder=None):
    if split!='dev':assert (ROOT/'locks/freeze.json').exists()
    dest=folder or ROOT/'runs'/split/f'{q}_{s}';dest.mkdir(exist_ok=True,parents=True)
    if (dest/'stats.csv').exists():return
    tick=time.perf_counter()
    if game is None:
        fn,cols=context(q,s);game=Game(fn,cols)
    fn,cols=game.fn,game.cols
    setup=time.perf_counter()-tick
    registered=np.arange(3);refs=game.refs;v=game.x;sc=game.dx[:,cols];rows=[];scores={};cost={};selections={};traces={};optinfo={}
    def start():return time.perf_counter(),game.counts()
    def elapsed(t):return np.r_[time.perf_counter()-t[0],game.counts()-t[1]]
    t=start();g=game.grad(v[None])[0];scores['gradient']=sc*g[cols];cost['gradient']=elapsed(t)
    t=start();yr=game.value(refs[:3]);target=game.y-yr;reference_cost=elapsed(t)
    for method in ['midpoint','ig','singletons','owen','kernelshap']:
        t=start();a=[];extra=np.zeros(4)
        for j in registered:
            op=s4.Oracle(fn,cols);op.r=refs[j].copy()
            if method=='midpoint':val=op.grad((v+op.r)/2)[0]*(v-op.r)
            elif method=='ig':
                x,w=np.polynomial.legendre.leggauss(16)
                val=(w@op.grad(op.r+(x[:,None]+1)/2*(v-op.r)))/2*(v-op.r)
            elif method=='singletons':
                val=np.zeros_like(v);val[cols]=game.y-game.evaluate([[i] for i in range(game.n)],[j],False).ravel()
            else:val=baseline(method,op)
            a.append(val[cols]);extra+=[op.rows,op.forward_batches,op.backwards,op.grad_rows]
        scores[method]=np.array(a);cost[method]=elapsed(t);cost[method][1:]+=extra
    t=start();gr=exact_greedy(game,[0,1,2],32);gc=elapsed(t)
    # Each prefix has an independently counted number of rows. Wall clock here is the shared full curve.
    for k in BUDGETS:
        seed=int(q)*31+k
        for method in scores:
            for tag,j in [('rank',0),('avg',None)]:
                key=method+'_'+tag;selections[key,k]=top(abs(scores[method][0]) if j==0 else abs(scores[method][:3]).mean(0),k)
                optinfo[key,k]=cost[method]
        selections['exact_greedy',k]=gr[k-1];optinfo['exact_greedy',k]=gc
        for name in ['mask','greedy6','static','random','owen_search','midpoint_search','s4']:
            t=start();extra=np.zeros(5)
            c=scores['gradient'][:3]
            if name=='mask':
                ss,soft,rel=mask_baseline(game,k,0,[0,1,2]);traces[name,k]=dict(soft=soft.tolist(),relaxed=rel)
            elif name=='s4':
                op=s4.Oracle(fn,cols);op.r=refs[0];credit=np.zeros_like(v);credit[cols]=c[0]
                ss,log=s4.search(op,credit,k,'iter',11);ss=np.array([np.where(cols==i)[0][0] for i in ss]);traces[name,k]=log
                extra=cost['gradient']+np.r_[0,op.rows,op.forward_batches,op.backwards,op.grad_rows]
            else:
                parent={'owen_search':'owen','midpoint_search':'midpoint'}.get(name,'gradient')
                c=scores[parent][:3]
                mode=name if name in ('random','static','greedy6') else 'static'
                ss,trace=run_search(game,c,target,k,mode,seed);traces[name,k]=trace
                extra=cost[parent]+reference_cost if mode!='random' else np.zeros(5)
            selections[name,k]=ss;optinfo[name,k]=elapsed(t)+extra
    np.savez_compressed(dest/'scores.npz',columns=cols,events=fn.events,x=v,refs=refs,**scores)
    write(dest/'lock.json',dict(selections={str(key):list(map(int,s)) for key,s in selections.items()},scores=sha(dest/'scores.npz')))
    write(dest/'probes.json',{str(key):v for key,v in traces.items()})
    # Separate forward pass on locked masks, including a previously unused empirical reference.
    for (method,k),sel in selections.items():
        t=start();ys=game.evaluate([sel],[0,1,2,3])[0];rm=game.y-game.evaluate([sel],[0,1,2],False)[0];verify=elapsed(t)
        err=abs(ys-game.y);secs,fwd,batches,rev,grows=optinfo[method,k]
        if method=='exact_greedy':fwd=3*sum(game.n-i for i in range(k))
        rows.append(dict(query=q,seed=s,k=k,method=method,worst=max(err[:3]),mean_error=err[:3].mean(),meanref=err[0],unseen=err[3],removal=rm[0],absolute=abs(rm[0]),probability=expit(game.y)-expit(game.y-rm[0]),empty=max(abs(target)),seconds=secs,forwards=fwd,batches=batches,backwards=rev,grad_rows=grows,verify_s=verify[0],setup=setup,prediction=game.y,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    pd.DataFrame(rows).to_csv(dest/'stats.csv',index=False);print(split,q,s,flush=True)
if __name__=='__main__':
    split=sys.argv[1];s=int(sys.argv[2])
    for q in registry().query('split==@split').index:do(int(q),s,split)
