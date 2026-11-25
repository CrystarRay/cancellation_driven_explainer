from base import *
from p_core import context,registry
from game_p import mask_baseline
from explainer_p import TemporalFeatureExplainer
def reproduce():
    df=pd.read_csv(P/'tables/all_results.csv');s=df.query("method=='anchored'").groupby('split').worst.mean()
    assert abs(s.test-.000936)<1e-6 and abs(s.reddit-.009796)<1e-6
    result=[]
    for name,q,seed in [('wikipedia',134655,11),('reddit',577884,0)]:
        expected=json.loads((P/f'traces/api_{name}_{q}.json').read_text())
        ex=TemporalFeatureExplainer(seed,8,dataset=name).explain(q)
        assert ex['selected_features']==expected['selected_features'] and abs(ex['retention_error']-expected['retention_error'])<1e-7
        result.append(dict(dataset=name,query=q,worlds=ex['native_worlds'],replica=ex['retention_error'],diff=ex['retention_error']-expected['retention_error'],seconds=ex['runtime']))
    dump('tables/reproduction.json',dict(original=s.to_dict(),fresh=result))
def qualify(g):
    x=g.x;t=time.perf_counter();y=g.value(x[None])[0];forward=time.perf_counter()-t
    t=time.perf_counter();grad=g.grad(x[None])[0];backward=time.perf_counter()-t
    wiki=g.rec['dataset']=='wiki';eps=1e-5 if wiki else .01
    u=np.zeros_like(x);u[g.cols]=np.random.default_rng(g.fn.query).normal(size=g.n);u/=np.linalg.norm(u)
    a,b=g.value(np.stack([x+eps*u,x-eps*u]));fd=abs((a-b)/(2*eps)-grad@u)
    assert abs(y-g.y)<(1e-8 if wiki else 1e-4) and fd<(2e-5 if wiki else .002)
    return dict(factual_error=abs(y-g.y),fd_error=fd,world_s=forward,gradient_s=backward)
def main():
    reproduce();rows=[];timing=[]
    for rec in queries():
        if rec['split']!='dev':continue
        seed=11 if rec['dataset']=='wiki' else 0
        t=time.perf_counter();g=game(rec,seed);setup=time.perf_counter()-t
        qc=qualify(g);grad=g.grad(g.x[None])[0];c=g.dx[:3,g.cols]*grad[g.cols];tar=g.y-g.value(g.refs[:3]);rr=[0,1,2]
        t=time.perf_counter();mask_baseline(g,8,0,rr,steps=4);mask=time.perf_counter()-t
        timing.append(dict(dataset=rec['dataset'],query=g.fn.query,setup=setup,mask4_s=mask,**qc))
        for k in BUDGETS:
            sel,_=adaptive(g,c,tar,k,'anchored',g.fn.query)
            ys=g.evaluate([sel],rr,False)[0]
            rows.append(dict(dataset=rec['dataset'],query=g.fn.query,k=k,minsup=min((1 if g.y>=0 else -1)*(g.y-ys))))
    d=pd.DataFrame(rows);d.to_csv(ROOT/'tables/floor_calibration.csv',index=False);pd.DataFrame(timing).to_csv(ROOT/'tables/pilot_cost.csv',index=False)
    dump('locks/floors.json',{ds:{str(k):min(0.,float(t.minsup.quantile(.25))) for k,t in z.groupby('k')} for ds,z in d.groupby('dataset')})
    state('G0','ADVANCE',result='Recomputed original 0.000936 / 0.009796; served one original query per dataset. Native finite differences passed in 10 new development contexts.',next='six branch trials',runtime='tables/pilot_cost.csv',numerics='tables/reproduction.json',version='original frozen Project P',cohorts='locks/queries.json',budget=list(BUDGETS))
if __name__=='__main__':main()
