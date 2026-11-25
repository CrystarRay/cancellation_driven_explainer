from diagnostics import *
from explainer_p2 import TemporalFeatureExplainerP2
def run(ds):
    recs=[r for r in queries() if r['dataset']==ds and r['split']=='test']
    paths=[];examples=[];seeds=[11,29,47] if ds=='wiki' else [0]
    for i,r in enumerate(recs):
        if ds=='wiki':paths.extend(depth(r))
        if i not in (0,len(recs)//2,len(recs)-1):continue
        for s in seeds:
            ex=TemporalFeatureExplainerP2(ds,s,8).explain(r['query'])
            dump(f"examples/{ds}_{r['query']}_{s}.json",ex)
            g=game(r,s);ix=[int(np.flatnonzero(g.cols==g.events.index(f['event_id'])*172+f['feature_index'])[0]) for f in ex['selected_features']]
            d=[]
            for mode in (True,False):
                val=g.points([ix],[0],mode)[0];d.append(nativecheck(g,val))
            examples.append(dict(dataset=ds,query=r['query'],seed=s,setup=ex['setup_seconds'],seconds=ex['runtime_seconds'],keep_error=d[0],remove_error=d[1],rss=ex['process_peak_kib']))
    if paths:pd.DataFrame(paths).to_csv(ROOT/'tables/test_depths.csv',index=False)
    pd.DataFrame(examples).to_csv(ROOT/f'tables/live_{ds}.csv',index=False)
if __name__=='__main__':run(sys.argv[1])
