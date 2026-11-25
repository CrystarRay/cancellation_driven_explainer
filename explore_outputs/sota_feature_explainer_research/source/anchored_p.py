from selection_p import *
def adaptive(game,c,target,k,mode,seed):
    rr=[0,1,2];start=top(abs(c[0]),k)
    initial=descend(start,c,target)
    if set(start)==set(initial):
        initial=greedy(c,target,k)
    if set(start)==set(initial):
        initial=start.copy();initial[-1]=np.setdiff1d(np.arange(game.n),start)[0]
    proposals=[start,initial];log=[];seen=set();best=np.inf
    for stage in range(3):
        ys=game.evaluate(proposals,rr)
        for s,y in zip(proposals,ys):
            seen.add(tuple(sorted(s)));log.append((list(map(int,s)),y.tolist()))
            loss=max(abs(game.y-y))
            if loss<best:best=loss;inc=np.sort(s);inc_y=y
        if stage==2:break
        slope=c
        if mode=='relinearize':
            slope=game.grad(game.points([inc],rr))[:,game.cols]*game.dx[:3,game.cols]
        res=game.y-inc_y if mode!='uncorrected' else target-c[:,inc].sum(1)
        _,drop,add=exchanges(inc,game.n)
        errors=np.max(abs(res[:,None]+slope[:,drop]-slope[:,add]),axis=0)
        proposals=[]
        for j in np.argsort(errors,kind='stable'):
            key=tuple(sorted((set(inc)-{drop[j]})|{add[j]}))
            if key in seen:continue
            proposals.append(np.array(key));seen.add(key)
            if len(proposals)==2:break
    return inc,log
def run(q,s,split,game=None,folder=None):
    if split!='dev':assert (ROOT/'locks/freeze.json').exists()
    dest=folder or ROOT/'runs'/split/f'{q}_{s}'
    if (dest/'revised.csv').exists():return
    if game is None:
        fn,cols=context(q,s);game=Game(fn,cols)
    pre=time.perf_counter();grad=game.grad(game.x[None])[0];c=game.dx[:3,game.cols]*grad[game.cols]
    target=game.y-game.value(game.refs[:3]);base=time.perf_counter()-pre;bc=game.counts().copy()
    # Greedy backward elimination, adapted from SIS to exactly k and max logit discrepancy.
    kept=list(range(game.n));rows=[];ss={};hist={};t=time.perf_counter();cnt=game.counts()
    def record(name,k,sel,seconds,counts):
        ss[str((name,k))]=list(map(int,sel))
        rows.append(dict(query=q,seed=s,k=k,method=name,seconds=seconds,forwards=counts[0],batches=counts[1],backwards=counts[2],grad_rows=counts[3]))
    while len(kept)>4:
        choices=[kept[:j]+kept[j+1:] for j in range(len(kept))];y=game.evaluate(choices,[0,1,2]);kept=choices[np.argmin(np.max(abs(game.y-y),axis=1))]
        if len(kept) in BUDGETS:record('backward_greedy',len(kept),kept,time.perf_counter()-t,game.counts()-cnt)
    for k in BUDGETS:
        for name in ['anchored','uncorrected','relinearize']:
            t=time.perf_counter();cnt=game.counts();sel,lg=adaptive(game,c,target,k,name,int(q)*31+k)
            record(name,k,sel,time.perf_counter()-t+base,game.counts()-cnt+bc);hist[str((name,k))]=lg
    write(dest/'revision_lock.json',dict(selections=ss,trace=hist))
    for r in rows:
        sel=ss[str((r['method'],r['k']))];t=time.perf_counter()
        ys=game.evaluate([sel],[0,1,2,3])[0];rm=game.y-game.evaluate([sel],[0,1,2],False)[0];err=abs(game.y-ys)
        r.update(worst=max(err[:3]),mean_error=np.mean(err[:3]),meanref=err[0],unseen=err[3],removal=rm[0],absolute=abs(rm[0]),probability=expit(game.y)-expit(game.y-rm[0]),verify_s=time.perf_counter()-t,empty=max(abs(target)),prediction=game.y,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    pd.DataFrame(rows).to_csv(dest/'revised.csv',index=False)
if __name__=='__main__':
    split=sys.argv[1];seed=int(sys.argv[2])
    for q in registry().query('split==@split').index:run(int(q),seed,split)
