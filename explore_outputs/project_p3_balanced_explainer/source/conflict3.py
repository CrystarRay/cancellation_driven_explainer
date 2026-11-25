"""Post-freeze explanatory audit. No output is provided to the selector."""
from run3 import *
def conflict(job):
    rec,seed=job;ds=rec['dataset'];folder=OUT/f"runs/test/{ds}_{rec['query']}_{seed}";z=pd.read_csv(folder/'metrics.csv');a=np.load(folder/'native.npz')
    g=open_game(rec,seed);target=g.y-g.value(g.refs[:3]);sign=1 if g.y>=0 else -1;floor0=floor(ds);rows=[]
    # Joint complement interaction eta = R + K - T on the *same* reference.
    for r in z[z.method.isin(['P2','P3','matched_policy'])].to_dict('records'):
        i=r['index'];K=g.y-a['keep'][i,:3];R=g.y-a['remove'][i,:3];eta=R+K-target
        bound=np.maximum(0,floor0-sign*target-abs(eta))
        feasible=sign*R>=floor0
        assert np.all(abs(K[feasible])+1e-9>=bound[feasible])
        for j in range(3):rows.append(dict(dataset=ds,seed=seed,query=g.fn.query,k=r['k'],method=r['method'],ref=j,target=sign*target[j],keep_residual=sign*K[j],suppression=sign*R[j],interaction=eta[j],bound_if_feasible=bound[j],floor=floor0))
    return rows
def run():
    recs=[r for r in read('locks/cohorts.json') if r['split']=='test']
    jobs=[(r,s) for r in recs for s in ([11,29,47] if r['dataset']=='wiki' else [0])]
    p.native.queries=p.wiki_index;p.assets();p.native.schedule()
    for s in [11,29,47]:p.native.net_record(s)
    with ProcessPoolExecutor(max_workers=8) as pool:rows=sum(pool.map(conflict,jobs),[])
    pd.DataFrame(rows).to_csv(OUT/'tables/native_conflict.csv',index=False)
if __name__=='__main__':run()
