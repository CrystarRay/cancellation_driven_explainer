from owen_b import *
from itertools import permutations,product
def one(r):
    ds=r['dataset'];sd=11 if ds=='wiki' else 0;pool=frame(r)['72'];cols=np.array(pool['cols']);g0=game(r,sd,72)
    # Within each native event choose fitting-varying cells, before evaluating the game.
    keep=[]
    for i,count in enumerate([3,3,2]):
        ix=np.flatnonzero(cols//172==i);keep.extend(ix[np.argsort(-g0.dx[:25,g0.cols[ix]].var(0),kind='stable')[:count]])
    g=game(r,sd,8,dict(events=pool['events'],cols=cols[keep].tolist()));masks=np.arange(256);sets=[np.flatnonzero(m&(1<<np.arange(8))) for m in masks]
    vals=g.evaluate(sets,[0])[:,0];groups=[np.flatnonzero(g.cols//172==j) for j in range(3)]
    exact=np.zeros(8);n=0
    for go in permutations(range(3)):
        for members in product(*[list(permutations(groups[j])) for j in go]):
            idx=0
            for cell in sum(members,()):
                nxt=idx|1<<int(cell);exact[cell]+=vals[nxt]-vals[idx];idx=nxt
            n+=1
    exact/=n;obs=[]
    for seed in [58213,58214,58215]:
        for outer in [8,32,550]:
            a,ct,sec,audit=author(g,outer=outer,inner=192,cap=8192,seed=seed)
            obs.append(dict(dataset=ds,query=r['query'],method='author',seed=seed,budget=outer,mae=abs(a-exact).mean(),scale=abs(exact).mean(),max_error=max(abs(a-exact)),efficiency=abs(a.sum()-(vals[-1]-vals[0])),worlds=ct[0],seconds=sec))
    paths=permutation(g,0,32)
    for n in [1,2,4,8,16,32]:
        a=np.mean([v[0] for v in paths[:n]],axis=0);obs.append(dict(dataset=ds,query=r['query'],method='permutation',seed=5519,budget=n,mae=abs(a-exact).mean(),scale=abs(exact).mean(),max_error=max(abs(a-exact)),efficiency=abs(a.sum()-(vals[-1]-vals[0])),worlds=paths[n-1][1][0],seconds=paths[n-1][2]))
    # Sampling uncertainty, not a floating-point exactness requirement.
    assert np.allclose(exact.sum(),vals[-1]-vals[0],atol=1e-10)
    np.savez_compressed(OUT/f'tables/exact_{ds}.npz',events=g.events,cols=g.cols,exact=exact,values=vals,paths=np.array([v[0] for v in paths]))
    return obs
def main():
    init();rr=[next(r for r in orig.get('locks/cohorts.json') if r['dataset']==ds and r['split']=='dev') for ds in DS]
    with ProcessPoolExecutor(2) as ex:z=sum(ex.map(one,rr),[])
    pd.DataFrame(z).to_csv(OUT/'tables/exact.csv',index=False)
    for r in rr:
        g=game(r,11 if r['dataset']=='wiki' else 0,72);rr0=orig.get('locks/final.json')['policy'];ss=solve(g,8,Policy(**rr0))[0]
        errs=[c.nativecheck(g,g.points([ss],[0],op)[0]) for op in [True,False]];assert max(errs)<(1e-8 if r['dataset']=='wiki' else 2e-5)
    state('qualification','Native cold keep/remove and small exact feature games verified; Monte Carlo departures quantified.', ['tables/exact.csv'])
if __name__=='__main__':main()
