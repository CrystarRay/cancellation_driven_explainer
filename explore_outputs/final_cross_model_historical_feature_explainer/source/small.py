"""Independent native coalition enumeration on a development query."""
from benchmark import *
from itertools import permutations,product,cycle
from unittest.mock import patch
def exact(ds,arch,seed):
    h=Host(ds,arch,seed);r=read(ROOT/f'configs/{ds}_cohort.json')[0];dim=h.raw.shape[1]
    full=r['pools'][next(iter(r['pools']))]
    r['pools']['8']=[c for j,n in enumerate([3,3,2]) for c in [a for a in full if a//dim==j][:n]]
    g=game(h,r,8);sets=[[i for i in range(8) if m>>i&1] for m in range(256)]
    logits=g.evaluate(sets,[0,1,2]);loss=abs(logits-g.y).mean(1);exact=np.zeros(8);n=0
    groups=[np.flatnonzero(g.cols//dim==j) for j in range(3)]
    for go in permutations(range(3)):
        for inside in product(*(permutations(groups[j]) for j in go)):
            mask=0;n+=1
            for block in inside:
                for i in block:
                    new=mask|(1<<i);exact[i]+=logits[new,0]-logits[mask,0];mask=new
    exact/=n
    op=BinaryOracle(g,0,256)
    with patch.object(pub,'FEATURES',dim):
        v=pub.Valuation(op,g.x,g.refs[0],g.events);env,wrapper,source=pub.author_components();order=cycle(permutations(sorted(g.events)))
        class Namespace:
            def __getattr__(self,k):return getattr(np,k)
            random=pub.SimpleNamespace(permutation=lambda v:np.array(next(order)))
        class Inner(wrapper):
            def __call__(self,x,**kwargs):return super().__call__(x,nsamples=254,**kwargs)
        env={**env,'np':Namespace(),'KernelExplainerWithNsamples':Inner};exec(source,env)
        sg=pub.SimpleNamespace(get_events=lambda:v.events);rv={e:torch.from_numpy(np.r_[1.,1.,row]) for e,row in zip(g.events,g.refs[0].reshape(-1,dim))}
        authors=np.concatenate([env['explain_event_monte_carlo'](v,0,0,1.,int(e),sg,sg,rv,True,6).values[0][2:] for e in g.events])[g.cols]
    import run_b
    with patch.object(run_b,'K',[4]):res,_,=greedy(g,False,2048)
    ix,c,sec,tr=res[4];mask=0
    for row in tr:
        j=min((i for i in range(8) if not mask>>i&1),key=lambda i:loss[mask|(1<<i)])
        assert abs(loss[mask|(1<<j)]-row['loss'])<2e-5
        mask|=1<<row['edit']
    sample=owen(g,dim);err=max(abs(authors-exact))
    assert err<2e-5
    dump(ROOT/f'tables/small_{ds}_{arch}_{seed}.json',dict(events=g.events,cols=g.cols,query=g.fn.query,exact=exact,exhaustive_author=authors,max_error=err,approx_mae=abs(sample-exact).mean(),worlds=op.used,greedy_trace=tr,regret=loss[mask]-min(loss[m] for m in range(256) if len(sets[m])==4)))
if __name__=='__main__':exact(sys.argv[1],sys.argv[2],int(sys.argv[3]))
