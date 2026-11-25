from game_p import *
def run(seed):
    rows=[];time_rows=[]
    for q in registry().query("split=='dev'").index:
        tic=time.perf_counter();fn,cols=context(q,seed);g=Game(fn,cols);prep=time.perf_counter()-tic
        grads=g.grad(g.x[None])[0];c=g.dx[:,cols]*grads[cols];base=g.value(g.refs);target=g.y-base
        for n in (16,32,64):
            sel=np.r_[np.arange(n//2),32+np.arange(n//2)]
            gn=Game(fn,cols[sel]);tic=time.perf_counter();y=gn.evaluate([[i] for i in range(n)],[0],False)
            time_rows.append(dict(seed=seed,query=q,n=n,seconds=time.perf_counter()-tic,rows=gn.rows,updates=fn.n_updates,setup=prep))
        for k in BUDGETS:
            options={'magnitude':np.argsort(-abs(c[0]))[:k],'greedy1':greedy(c[:1],target[:1],k),'greedy3':greedy(c[:3],target[:3],k)}
            for ss in (0,1):
                s,_,relaxed=mask_baseline(g,k,ss,[0,1,2],steps=12);options['mask'+str(ss)]=s
                rows.append(dict(query=q,seed=seed,k=k,method='relaxed'+str(ss),worst=relaxed))
            for method,s in options.items():
                e=abs(g.evaluate([s],list(range(5)))[0]-g.y)
                rows.append(dict(query=q,seed=seed,k=k,method=method,worst=max(e[:3]),one=e[0],outside=e[3],zero=e[4],empty=max(abs(target[:3])),removed=g.y-g.evaluate([s],[0],False)[0,0],selection=json.dumps(list(map(int,s)))))
    pd.DataFrame(rows).to_csv(ROOT/f'tables/breadth_{seed}.csv',index=False)
    pd.DataFrame(time_rows).to_csv(ROOT/f'tables/scaling_{seed}.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]))
