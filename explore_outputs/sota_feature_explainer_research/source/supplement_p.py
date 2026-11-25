from game_p import *
from pathlib import Path
def run():
    amounts=[];samp=[];ig=[]
    donors=pd.read_csv(ROOT/'tables/donors.csv')
    for q in registry().query("split=='dev'").index:
        pick=donors[donors['query']==q].event.to_list();alt=pd.read_csv(ROOT/f'tables/events_{q}.csv.gz').sort_values('event',ascending=False)
        choices=pick+[int(alt[~alt.event.isin(pick)].event.iloc[0])]
        for count in [1,2,3]:
            t=time.perf_counter();fn=native.get_context(11,q,choices[:count]);setup=time.perf_counter()-t
            # Equal total eligible width (24) at three different event counts.
            cols=np.concatenate([j*172+np.random.default_rng(e).permutation(172)[:24//count] for j,e in enumerate(choices[:count])])
            x=fn.x.numpy();data=np.tile(x,(len(cols),1));data[np.arange(len(cols)),cols]=fn.ref.numpy()[cols]
            t=time.perf_counter()
            with torch.no_grad(): vals=torch.cat([fn(a) for a in torch.tensor(data).split(12)]).numpy()
            amounts.append(dict(query=q,events=count,eligible=len(cols),seconds=time.perf_counter()-t,setup=setup,updates=fn.n_updates,max_effect=max(abs(fn.native-vals))))
        fn,cols=context(q,11);z=Game(fn,cols)
        saved=np.load(ROOT/f'runs/dev/{q}_11/scores.npz')
        for ref in range(3):
            for rep in [1,2]:
                op=s4.Oracle(fn,cols);op.r=z.refs[ref].copy()
                v=s4.published.Valuation(op,op.x,op.r,fn.events)
                a=s4.published.run_temporal(v,int(q)+7919*rep,1)[cols]
                b=saved['owen'][ref];a8=np.argsort(-abs(a))[:8];b8=np.argsort(-abs(b))[:8]
                samp.append(dict(query=q,reference=ref,repeat=rep,cap=408,baseline_cap=96,rows=op.rows,mae=np.mean(abs(a-b)),overlap=len(set(a8)&set(b8))/len(set(a8)|set(b8))))
            op=s4.Oracle(fn,cols);r=z.refs[ref];g,w=np.polynomial.legendre.leggauss(32)
            a=(w@op.grad(r+(g[:,None]+1)/2*(z.x-r)))/2*(z.x-r)
            delta=z.y-z.value(r[None])[0];ig.append(dict(query=q,reference=ref,diff16_32=np.max(abs(saved['ig'][ref]-a[cols])),completeness16=abs(sum(saved['ig'][ref])-delta),completeness32=abs(sum(a)-delta)))
    for label,vals in [('event_scaling',amounts),('resampling',samp),('ig_convergence',ig)]:pd.DataFrame(vals).to_csv(ROOT/f'tables/{label}.csv',index=False)
if __name__=='__main__':run()
