"""Clean-process end-to-end serving, deterministic repetition and independent replay parity."""
from explainer_p3 import *
def run(ds):
    recs=[r for r in read('locks/cohorts.json') if r['dataset']==ds and r['split']=='test'][:4];logs=[];seen={}
    for rep in ('cold_workload','warm_workload'):
        start=time.perf_counter()
        for i,rec in enumerate(recs):
            q=rec['query'];ex=TemporalFeatureExplainerP3(ds,feature_budget=8).explain(q)
            ids=[(x['event_id'],x['feature_index']) for x in ex['selected_features']]
            if rep=='cold_workload':
                seen[q]=ids
                if i==0:write(f'examples/{ds}_{q}.json',ex)
            else:assert ids==seen[q]
            logs.append(dict(dataset=ds,workload=rep,query=q,elapsed=ex['runtime_seconds'],selection=ex['selection_seconds'],verify=ex['verification_seconds'],setup=ex['setup_seconds'],worlds=ex['forward_evaluations'],backwards=ex['backward_evaluations'],rss_kib=ex['process_peak_kib']))
        for row in logs[-len(recs):]:row['workload_elapsed']=time.perf_counter()-start
    g=open_game(recs[0],11 if ds=='wiki' else 0);ex=read(f'examples/{ds}_{recs[0]["query"]}.json')
    s=np.flatnonzero(ex['selected_mask']);x=g.points([s],[0],False)[0];cold=nativecheck(g,x);write(f'tables/independent_mutable_{ds}.json',dict(query=g.fn.query,error=cold))
    pd.DataFrame(logs).to_csv(OUT/f'tables/serve_{ds}.csv',index=False)
if __name__=='__main__':run(sys.argv[1])
