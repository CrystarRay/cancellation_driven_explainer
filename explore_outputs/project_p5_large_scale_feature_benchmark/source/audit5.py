"""Benchmark provenance, history denominators, total workload and strict value checks."""
from analyze5 import *
from strict4 import canonical,exclusion_bank
from enroll5 import refs
from importlib.metadata import version
def main():
    recs=read('QUERY_COHORTS.json');cm=read('CHECKPOINT_MANIFEST.json')
    src={f.name:c.digest(f) for f in (OUT/'source').glob('*.py')};locks=read('locks/test.json')
    assert all(src[k]==v for k,v in locks['source'].items())
    assert all(c.digest(P4/'source'/k)==v for k,v in c.read('locks/freeze.json')['source'].items())
    hist=[];distance=[];deadline=[]
    for ds in DS:
        raw=p.raw(ds);rs=[r for r in recs if r['dataset']==ds];prev=set(i for r in rs for i in r['fit_ids']);dev=set(i for r in rs if r['split']!='test' for i in refs()[ds,r['query']]['unseen'])
        base=np.vstack([exclusion_bank(ds),raw[list(prev|dev)],*[np.asarray(raw[r['fit_ids']],float).mean(0)[None] for r in rs]])
        full=pd.read_csv(p.DATA/f'ml_{("wikipedia" if ds=="wiki" else ds)}.csv').set_index('e_idx');native=timeindex_native(ds)
        for r in rs:
            q=r['query']; assert abs(full.loc[q,'ts']-r['time'])<1e-6
            z=eventframe(ds,q);frame=z[z.affected_states<=48];ee=pools()[ds,q]['1152']['events']
            meta=z.loc[ee]
            hist.append(dict(dataset=ds,query=q,split=r['split'],raw_prior=int((full.ts<r['time']).sum()),native_prior=int((native<r['time']).sum()),reachable=len(z),feasible=len(frame),feasible_max_min=frame.min_recurrent.max(),primary_max_min=meta.min_recurrent.max(),feasible_max_age=frame.age.max(),primary_max_age=meta.age.max()))
            if r['split']!='test':continue
            ids=refs()[ds,q]['unseen'];pool=pools()[ds,q];old=set()
            for width in WIDTH:
                v=pool[str(width)];addr={(v['events'][a//172],a%172) for a in v['cols']};assert len(addr)==width and old<=addr;old=addr
                cc=np.unique(np.array(v['cols'])%172);bb=base[:,cc];blocked={canonical(x) for x in bb}
                observed=[canonical(raw[i,cc]) for i in ids];assert len(set(observed))==8 and not set(observed)&blocked
                mind=min(np.linalg.norm(bb-raw[i,cc],axis=1).min() for i in ids)
                distance.append(dict(dataset=ds,query=q,d=width,excluded=len(bb),nearest_previous=float(mind),unseen_vectors=8))
    tab('history_coverage.csv',hist);tab('strict_audit.csv',distance)
    counts=[]
    for f in sorted((OUT/'runs').glob('*/*/metrics.csv')):
        qfolder=f.parent;z=pd.read_csv(f);first=z.iloc[0];ds=first.dataset;seed=int(first.seed);q=int(first['query'])
        model=cm['wikipedia'][str(seed)] if ds=='wiki' else cm['reddit']
        with np.load(qfolder/'native.npz') as a:
            rec=next(r for r in recs if r['dataset']==ds and r['query']==q)
            save(qfolder/'identity.json',dict(phase=qfolder.parent.name,dataset=ds,query=q,seed=seed,checkpoint_sha256=model['sha256'],p4_frozen_source=c.read('locks/freeze.json')['source']['search4.py'],native_data='native.npz',signed_scores='credits.npz',event_provenance=f'census/{ds}_{q}.csv.gz',fit_mean_source=rec['fit_ids'],verification_ids=a['reference_ids'][[0,1,2,*range(25,33)]],native_precision=model.get('precision',model.get('native_precision')),cache='factual native committed states or factual TGAT tree, shared across methods'))
            counts.append(dict(phase=qfolder.parent.name,dataset=ds,query=q,seed=seed,d=int(first.d),methods=z.method.nunique(),selections=len(z),standalone_worlds=int(z.worlds.sum()),standalone_backwards=int(z.back.sum()),distinct_masks=len(a['masks']),physical_verification_worlds=len(a['masks'])*22,physical_verification_s=z.verify_s.iloc[0]*len(a['masks']),max_rss_kib=z.peak_kib.max()))
    tab('workload.csv',counts);save('locks/package.json',dict(source=src,dependencies=cm['main_repo_head'],versions={v:version(v) for v in ['numpy','scipy','pandas','shap','torch','matplotlib']},native_world_semantics='One batched history row, including differentiated rows',cost_policy='Standalone charges include attribution acquisition; physical shared verification deduplicates identical masks.'))
def timeindex_native(ds):return p.wiki_index().time if ds=='wiki' else p.assets()[1].set_index('e_idx').ts
if __name__=='__main__':main()
