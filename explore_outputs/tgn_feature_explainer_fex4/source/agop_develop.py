"""Evaluate the registered revision on FEX3 development with its sealed cached inputs."""
import json,time,sys
import numpy as np,pandas as pd
from agop import ROOT,FEX3,GEOMETRY,sha,geometry,reconcile,score
sys.path.insert(0,str(FEX3/'source'))
from model_data import load_context
from run import Calls,rank,evaluate,KS

def run(seed):
    out=ROOT/'agop'/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
    ids=pd.read_csv(FEX3/'cohort.csv').query('split=="dev"')['query'].tolist()
    gram,basis=geometry(seed)
    rows=[];arrays={};scores_by_query={};records=[]
    for q in ids:
        path=FEX3/'runs/dev'/f'seed{seed}'/str(q)/'base/L2'
        with np.load(path/'scores.npz') as z:
            x=z['x'];ref=z['reference'];mid=z['original_midpoint'];grad=z['original_gradient']
            base=z['original_agop']
        assert np.allclose(base,((grad.reshape(2,172)@basis)@basis.T).ravel()*(x-ref),atol=1e-12)
        tab=pd.read_csv(path/'event_totals.csv').query('method=="ig16"')
        b=tab.event_owen_total.to_numpy();a=reconcile(mid,x-ref,b,gram)
        addr=rank(a); arrays[str(q)]=a;scores_by_query[q]=(x,ref,addr,float(tab.original.iloc[0]))
        for k in KS:
            rows.append(dict(query=q,k=k,method='agop_secant',indices=addr[:k].tolist(),events=tab.event.to_list()))
    np.savez_compressed(out/'new_scores.npz',**arrays)
    (out/'selections.json').write_text(json.dumps(rows)+'\n')
    lock={name:sha(out/name) for name in ('selections.json','new_scores.npz')}
    lock['protocol']=sha(ROOT/'agop/REVISION_PROTOCOL.md');lock['implementation']=sha(ROOT/'source/agop.py');lock['geometry']=sha(GEOMETRY/f'seed{seed}/geometry.npz')
    (out/'lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    for q,(x,ref,order,y) in scores_by_query.items():
        oracle=Calls(load_context(seed,q,2))
        t=time.perf_counter();reproduced=score(oracle,x,ref,q,seed,'agop_secant');cost=time.perf_counter()-t
        assert np.allclose(reproduced,arrays[str(q)],atol=3e-12,rtol=1e-12)
        for method,k,v in evaluate(oracle,x,ref,{('agop_secant',k):order[:k] for k in KS},y):
            records.append(dict(seed=seed,query=q,method=method,k=k,online_seconds=cost,**v))
        for phase,methods in [('base',['agop','midpoint','ig16','owen4','ablation']),('v1',['v1'])]:
            old=FEX3/'runs/dev'/f'seed{seed}'/str(q)/phase/'L2'
            d=pd.read_csv(old/'fidelity.csv')
            for r in d[d.method.isin(methods)].to_dict('records'):
                records.append(dict(seed=seed,query=q,**r))
    assert sha(out/'selections.json')==lock['selections.json']
    pd.DataFrame(records).to_csv(out/'development.csv',index=False)
    games=[]
    path=FEX3/'subgames/dev'/f'seed{seed}'
    edge=np.load('/home/chenruizhang/projects/new_direction_for_tgnn/assets/wikipedia/edge_features.npy',mmap_mode='r')
    for f in sorted(path.glob('q*.npz')):
        q=int(f.stem[1:]);x,ref,_,_=scores_by_query[q]
        with np.load(f) as z:
            ix=z['ids'];truth=z['exact'];d=np.zeros_like(x);d[ix]=x[ix]-ref[ix]
            a=np.zeros_like(x);a[ix]=z['midpoint'];b=np.array([truth[:4].sum(),truth[4:].sum()])
            ours=reconcile(a,d,b,gram)[ix]
            for m,est in [('agop_secant',ours),('v1',z['v1']),('midpoint',z['midpoint']),('ig16',z['ig16']),('owen4',z['owen4'])]:
                games.append(dict(seed=seed,query=q,method=m,mae=abs(est-truth).mean()))
    pd.DataFrame(games).to_csv(out/'exact_games.csv',index=False)

def decide():
    d=pd.concat([pd.read_csv(ROOT/'agop'/f'seed{s}/development.csv') for s in [11,29,47]],ignore_index=True)
    d.to_csv(ROOT/'agop/development.csv',index=False)
    means=d.groupby('method')[['comp','suff','matched']].mean()
    means.to_csv(ROOT/'agop/means.csv');a=means.loc['agop_secant']
    comparisons={}
    for m,row in means.iterrows():
        c=a.comp-row.comp;e=row.suff-a.suff
        comparisons[m]=dict(removal_gain=c,retention_error_reduction=e,passed=bool(min(c,e)>=-.005 and max(c,e)>=.005))
    rec='agop_secant' if comparisons['agop']['passed'] else 'agop16'
    result=dict(primary=rec,distinctive_development_gain_over_isotropic=bool(comparisons['v1']['passed']),comparisons=comparisons,
                weights='FEX1 fitting gradients only; no geometry refit or rank selection from outcome.',protocol=sha(ROOT/'agop/REVISION_PROTOCOL.md'),implementation=sha(ROOT/'source/agop.py'))
    (ROOT/'agop/decision.json').write_text(json.dumps(result,indent=2)+'\n');print(means,result,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='decide':decide()
    else:run(int(sys.argv[1]))
