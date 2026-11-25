from game_p import *
from validate_native import full_logit,empty,replay_step
def run(split,seed):
    if split=='test':assert (ROOT/'locks/freeze.json').exists()
    out=[];groups=native.schedule()[0];seen=0
    for q in registry().query('split==@split').index:
        fn,cols=context(q,seed);g=Game(fn,cols);rng=np.random.default_rng(q);u=np.zeros(len(g.x));u[cols]=rng.normal(size=len(cols));u/=np.linalg.norm(u)
        y=g.value(np.stack([g.x,g.x+1e-5*u,g.x-1e-5*u]));fd=(y[1]-y[2])/2e-5;ad=g.grad(g.x[None])[0]@u
        val=dict(query=q,seed=seed,factual=abs(y[0]-g.y),fd=fd,autograd=ad,fd_error=abs(fd-ad),updates=fn.n_updates,commits=fn.n_commits)
        assert val['factual']<1e-8 and val['fd_error']<2e-5
        if seen==0:
            df=pd.read_csv(ROOT/'tables/donors.csv');first=int(df[df['query']==q].batch.min());net,ck=native.net_record(seed)
            assert sha(ck['path'])==ck['sha256'] and not any(p.requires_grad for p in net.parameters())
            with torch.no_grad():
                t=time.perf_counter();mem,last=empty(net)
                for group in groups[:first]:mem,last=replay_step(net,mem,last,group)
                vals=g.points([np.arange(0,64,3)],[0]);row=registry().loc[q].to_dict()
                y0,s=full_logit(net,groups,(mem,last,first),int(row['batch']),row,fn.events,torch.tensor(vals[0]),slow=True)
                val.update(native=y0,mutable_residual=abs(y0-g.value(vals)[0]),prefix_s=time.perf_counter()-t,downstream_s=s,checkpoint=ck['sha256'])
                assert val['mutable_residual']<1e-8
        out.append(val);seen+=1
    pd.DataFrame(out).to_csv(ROOT/f'tables/numerical_{split}_{seed}.csv',index=False)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
