"""Post-freeze diagnostic. Grant a worst-loss control P2's per-query resource counts."""
from search import *
from runner_p2 import ranked
from math import comb
def fixed(g,k,rounds,refreshes):
    c=g.grad(g.x[None])[0][g.cols]*g.dx[:3,g.cols];target=g.y-g.value(g.refs[:3])
    start=top(abs(c[0]),k);init=descend(start,c,target)
    if set(start)==set(init):init=greedy(c,target,k)
    if set(start)==set(init):
        init=start.copy();init[-1]=np.setdiff1d(np.arange(g.n),start)[0]
    bank=[start,init];best=np.inf;seen=set()
    for i in range(rounds+1):
        ys=g.evaluate(bank,[0,1,2])
        for s,y in zip(bank,ys):
            seen.add(tuple(sorted(s)));obj=max(abs(g.y-y))
            if obj<best:high=np.sort(s);best=obj;res=g.y-y
        if i==rounds:break
        slope=c if i>=refreshes else g.grad(g.points([high],[0,1,2]))[:,g.cols]*g.dx[:3,g.cols]
        _,drop,add=exchanges(high,g.n);order=np.argsort(np.max(abs(res[:,None]+slope[:,drop]-slope[:,add]),axis=0),kind='stable')
        bank=[]
        for j in order:
            s=tuple(sorted((set(high)-{drop[j]})|{add[j]}))
            if s in seen:continue
            bank.append(np.array(s));seen.add(s)
            if len(bank)==2:break
    return high
def qualification(rec,g):
    cols=np.concatenate([g.cols[i*24:i*24+2] for i in range(3)])
    # Construct a six-cell hierarchical game by fixing every other address as observed.
    r=g.x.copy();r[cols]=g.refs[0,cols];gg=Game(g.fn,cols,r[None]);g.fn.ref=torch.tensor(r)
    bits=(np.arange(64)[:,None]>>np.arange(6))&1;x=np.tile(g.x,(64,1));x[:,cols]=np.where(bits,g.x[cols],r[cols]);y=gg.value(x)
    exact=np.zeros(6)
    for j in range(6):
        group=j//2;others=[m for m in range(3) if m!=group]
        for u in range(4):
            for w in range(2):
                off=sum(3<<(2*a) for ix,a in enumerate(others) if u&(1<<ix))+(w<<(j^1))
                exact[j]+=(y[off|1<<j]-y[off])/(6*comb(2,u.bit_count()))
    assert abs(exact.sum()-(y[63]-y[0]))<1e-7
    scores=ranked(gg,'owen');return dict(query=g.fn.query,exact=exact,sampled=scores,mae=float(abs(exact-scores).mean()),efficiency=abs(scores.sum()-y[63]+y[0]))
def main(ds,seed):
    rows=[];qual=[];recs=[r for r in queries() if r['dataset']==ds and r['split']=='test']
    for idx,r in enumerate(recs):
        q=r['query'];p=ROOT/f'runs/test/{ds}_{q}_{seed}';g=game(r,seed);meta=pd.read_csv(p/'metrics.csv');traces=load(p/'trajectory.json')
        if idx<2:qual.append(qualification(r,g))
        sels=[]
        for k in BUDGETS:
            tr=traces[f'final.{k}'];limit=max(a['stage'] for a in tr['trace']);refresh=tr['details'].get('refreshes',0)
            t=time.perf_counter();cnt=g.counts();s=fixed(g,k,limit,refresh);cnt=g.counts()-cnt;elapsed=time.perf_counter()-t
            bench=meta[(meta.method=='final')&(meta.k==k)].iloc[0]
            assert cnt[0]==bench.selection_worlds and cnt[2]==bench.backwards
            sels.append((k,s,bench,elapsed))
        g.refs,g.ids=reference_rows(r,g.x,True);g.dx=g.x-g.refs
        for k,s,z,elapsed in sels:
            refs=[0,1,2,*range(25,33)];err=abs(g.y-g.evaluate([s],refs)[0]);rem=(1 if g.y>=0 else -1)*(g.y-g.evaluate([s],refs,False)[0])
            rows.append(dict(dataset=ds,seed=seed,query=q,k=k,mask=json.dumps(s.tolist()),selection_worlds=z.selection_worlds,backwards=z.backwards,seconds=elapsed,in_worst=err[:3].max(),out_mean=err[3:].mean(),minsup=min(rem[:3]),feasible=int(min(rem[:3])>=z.tau),p2_in_gain=err[:3].max()-z.in_worst,p2_out_gain=err[3:].mean()-z.out_mean))
    pd.DataFrame(rows).to_csv(ROOT/f'tables/matched_{ds}_{seed}.csv',index=False);dump(f'tables/owen_small_{ds}_{seed}.json',qual)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
