"""Fixed sequential multi-query workload with a fresh process for each predictor."""
from explainer_p2 import *
def run(ds):
    seed=11 if ds=='wiki' else 0
    recs=[r for r in queries() if r['dataset']==ds and r['split']=='test'][:6];rows=[]
    for label in ('cold_start','warm_repeat'):
        t=time.perf_counter();outputs=[]
        for r in recs:
            ex=TemporalFeatureExplainerP2(ds,seed,8).explain(r['query']);outputs.append(ex)
        elapsed=time.perf_counter()-t
        rows.append(dict(dataset=ds,treatment=label,queries=len(outputs),seconds=elapsed,setup=sum(v['setup_seconds'] for v in outputs),select=sum(v['selection_seconds'] for v in outputs),verify=sum(v['verification_seconds'] for v in outputs),worlds=sum(v['selection_worlds']+v['verification_worlds'] for v in outputs),rss_kib=outputs[-1]['process_peak_kib']))
        masks=[[ (v['event_id'],v['feature_index']) for v in x['selected_features']] for x in outputs]
        if label=='cold_start':base=masks
        else:assert masks==base
    pd.DataFrame(rows).to_csv(ROOT/f'tables/throughput_{ds}.csv',index=False)
if __name__=='__main__':run(sys.argv[1])
