from run5 import *
class Limit(Exception):pass
def author(g,ri):
    op=p.s4.Oracle(g.fn,g.cols);op.r=g.refs[ri].copy();forward=op.forward
    def bounded(xs):
        remaining=8192-op.rows
        if len(xs)>remaining:
            if remaining:forward(xs[:remaining])
            raise Limit('8192-world acquisition ceiling')
        return forward(xs)
    op.forward=bounded;t=time.perf_counter();v=None
    try:v=np.asarray(p.baseline('owen',op))[g.cols]
    except Limit:pass
    return v,np.array([op.rows,op.forward_batches,op.backwards,op.grad_rows]),time.perf_counter()-t
def perm(g,ri):
    t=time.perf_counter();co=g.counts();rng=np.random.default_rng([5519,g.fn.query,g.n,ri]);runs=[]
    for _ in range(2):
        order=np.concatenate([rng.permutation(np.flatnonzero(g.cols//172==e)) for e in rng.permutation(len(g.events))])
        z=g.refs[ri].copy();previous=g.value(z[None])[0];credit=np.zeros(g.n)
        live=[i for i in order if g.dx[ri,g.cols[i]]!=0]
        for a in range(0,len(live),12):
            cc=live[a:a+12];v=[]
            for j in cc:
                z[g.cols[j]]=g.x[g.cols[j]];v.append(z.copy())
            val=g.value(np.array(v));credit[cc]=np.diff(np.r_[previous,val]);previous=val[-1]
        assert abs(previous-g.y)<(1e-8 if g.rec['dataset']=='wiki' else 2e-5)
        runs.append(credit)
    return np.mean(runs,axis=0),g.counts()-co,time.perf_counter()-t,np.array(runs)
def greedy(g):
    used=[];out={};start=time.perf_counter();before=g.counts();trace=[]
    for i in range(32):
        choices=np.setdiff1d(np.arange(g.n),used)
        # Deduplicate all equal feature worlds within a forward step.
        refm={};ix=[];xx=[]
        for cc in np.array_split(choices,max(1,(len(choices)+39)//40)):
            x=g.points([used+[int(j)] for j in cc],[0,1,2])
            for row in x:
                key=row.tobytes()
                if key not in refm:refm[key]=len(xx);xx.append(row)
                ix.append(refm[key])
        if (g.counts()-before)[0]+len(xx)>8192:break
        values=g.value(np.asarray(xx))[ix].reshape(-1,3)
        loss=abs(values-g.y).mean(1);j=loss.argmin();used.append(int(choices[j]));trace.append(dict(edit=used[-1],loss=loss[j]))
        if len(used) in K:out[len(used)]=(used.copy(),(g.counts()-before).copy(),time.perf_counter()-start,trace.copy())
    return out,len(used),int((g.counts()-before)[0]),time.perf_counter()-start
def one(job):
    r,seed,d=job;ds=r['dataset'];q=r['query'];folder=OUT/f'runs/cost/{ds}_{q}_{seed}_{d}';folder.mkdir(exist_ok=True,parents=True)
    if (folder/'metrics.csv').exists():return
    t=time.perf_counter();g=load_game(r,seed,pools()[ds,q][str(d)]);setup=time.perf_counter()-t
    timers=instrument(g);sel={};attrs={};tr={};records=[];log=[];roster={};paths={}
    for ri in range(3):
        val,cnt,sec,xx=perm(g,ri);roster['perm'+str(ri)]=(val,cnt,sec);paths[str(ri)]=xx
        if ri==0 or roster['author0'][0] is not None:
            val,cnt,sec=author(g,ri);roster['author'+str(ri)]=(val,cnt,sec)
            log.append(dict(method='author',reference=ri,complete=val is not None,worlds=int(cnt[0]),seconds=sec))
    np.savez_compressed(folder/'permutations.npz',**paths)
    for name in ['ablation','kernel']:
        start=time.perf_counter();before=g.counts();val=b.credit(g,name);roster[name]=(val,g.counts()-before,time.perf_counter()-start)
    gp,h,gw,gs=greedy(g);log.append(dict(method='greedy',attained_k=h,worlds=gw,seconds=gs))
    save(folder/'capacity.json',log)
    for k in K:
        def record(name,ss,v,trace,calls,sec,at,fw=0.,bw=0.):
            tag=name+'.'+str(k);sel[tag]=list(map(int,ss));attrs[tag]=v;tr[tag]=trace
            records.append(dict(dataset=ds,query=q,seed=seed,d=d,k=k,method=name,tag=tag,worlds=int(calls[0]),back=int(calls[2]),grad_rows=int(calls[3]),attr_s=at,select_s=sec,forward_s=fw,reverse_s=bw))
        if k in gp:
            ss,cnt,sec,trace=gp[k];record('greedy',ss,np.array([]),trace,cnt,sec,0.)
        for m in ['perm','author','ablation','kernel']:
            key=m+'0' if m in ['perm','author'] else m
            val,cnt,sec=roster[key]
            if val is None:continue
            t=time.perf_counter();ss=p.top(abs(val),k);record(m,ss,val,[],cnt,sec+time.perf_counter()-t,sec)
            before=g.counts();t=time.perf_counter();t0=timers.copy();ss,trace,_,sv=s.solve(g,k,s.BASE,initial=val)
            record('wrap_'+m,ss,sv,trace,cnt+g.counts()-before,sec+time.perf_counter()-t,sec,timers['forward_s']-t0['forward_s'],timers['reverse_s']-t0['reverse_s'])
            if m in ['perm','author'] and all(roster.get(m+str(i),[None])[0] is not None for i in range(3)):
                slope=np.zeros((25,g.n));info=[roster[m+str(i)] for i in range(3)];slope[:3]=[u[0] for u in info]
                before=g.counts();t=time.perf_counter();ss,trace,_,sv=s.solve(g,k,s.BASE,slopes=slope);sec3=sum(u[2] for u in info)
                record(m+'_guided',ss,sv,trace,sum(u[1] for u in info)+g.counts()-before,time.perf_counter()-t+sec3,sec3)
        for name in ['grad_low','grad_high','grad_extended']:
            before=g.counts();start=time.perf_counter();t0=timers.copy();ss,trace,_,v=wrap(g,k,name)
            record(name,ss,v,trace,g.counts()-before,time.perf_counter()-start,0.,timers['forward_s']-t0['forward_s'],timers['reverse_s']-t0['reverse_s'])
        # Nested random native search. The same stream is available under every budget.
        options=freshsets(g,k,42);loss=[];before=g.counts();start=time.perf_counter()
        for n,cap in [(2,8),(5,16),(10,32),(21,64),(42,128)]:
            loss.extend(abs(g.evaluate(options[len(loss):n],[0,1,2])-g.y).mean(1))
            record('random'+str(cap),options[np.argmin(loss)],np.array([]),[dict(loss=loss.copy())],g.counts()-before,time.perf_counter()-start,0.)
    arraysave(folder,sel,tr,attrs);verify(g,records,sel,folder,setup,buildcost(ds,q));print('cost',ds,q,d,flush=True)
if __name__=='__main__':
    init();assert (OUT/'locks/test.json').exists()
    recs=read('QUERY_COHORTS.json');jobs0=[(r,11 if ds=='wiki' else 0,d) for ds in DS for r in [x for x in recs if x['split']=='test' and x['dataset']==ds][:2] for d in WIDTH]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('P5_COST_WORKERS',16))) as ex:list(ex.map(one,jobs0))
