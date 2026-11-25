"""Independent release checks and sequential multi-query serving workload."""
from explainer4 import *
def check(ds):
    seed=11 if ds=='wiki' else 0;recs=[r for r in read('COHORT_MANIFEST.json') if r['split']=='test' and r['dataset']==ds][:4];logs=[];masks={}
    for rep in ['cold','repeat']:
        start=time.perf_counter()
        for i,r in enumerate(recs):
            ex=TemporalFeatureExplainerP4(ds,seed,8).explain(r['query'])
            s=tuple(np.flatnonzero(ex['selected_mask']));assert len(s)==8
            if rep=='cold':
                masks[r['query']]=s
                if not i:save(f'examples/{ds}_{r["query"]}.json',ex)
            else:assert s==masks[r['query']]
            logs.append(dict(dataset=ds,query=r['query'],run=rep,elapsed=ex['runtime_seconds'],worlds=ex['forward_evaluations'],back=ex['backward_evaluations'],setup=ex['setup_seconds'],select_s=ex['selection_seconds'],verify_s=ex['verification_seconds'],peak=ex['peak_rss_kib']))
        duration=time.perf_counter()-start
        for row in logs[-4:]:row['workload_seconds']=duration
    rec=recs[0];g=game(rec,seed);s=masks[rec['query']];err=nativecheck(g,g.points([s],[0],False)[0]);table('serve_'+ds+'.csv',logs);save('tables/cold_'+ds+'.json',dict(query=g.fn.query,error=err))
if __name__=='__main__':check(sys.argv[1])
