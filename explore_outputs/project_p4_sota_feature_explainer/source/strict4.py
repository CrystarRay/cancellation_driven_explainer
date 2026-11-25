"""Independent secondary verification using donors with no value matches across cohorts."""
from core4 import *
from analysis4 import contrasts
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

@lru_cache(None)
def exclusion_bank(ds):
    recs=[r for r in read('COHORT_MANIFEST.json') if r['dataset']==ds]
    ids=set(i for r in recs for i in r['fit_ids'])
    for c in read('REFERENCE_MANIFEST.json')['contexts']:
        if c['dataset']==ds and c['phase'] not in ['test','wide']:ids.update(i for i in c['ids'] if i>=0)
    raw=p.raw(ds);means=[np.asarray(raw[r['fit_ids']],float).mean(0) for r in recs]
    return np.vstack([raw[sorted(ids)],means])
def canonical(values):
    a=np.asarray(values,dtype=float).copy();a[a==0]=0.;return a.tobytes()
def one(job):
    rec,seed,d=job;ds=rec['dataset'];q=rec['query'];phase='wide' if d==96 else 'test'
    orig=OUT/f'runs/{phase}/{ds}_{q}_{seed}_{d}';dest=OUT/f'runs/strict/{ds}_{q}_{seed}_{d}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'metrics.csv').exists():return
    a=np.load(orig/'native.npz');cols=a['cols'];coord=cols%172;raw=p.raw(ds)
    # Sorting unique feature indices preserves equality on the eligible repeated cells.
    unique=np.unique(coord);bank=exclusion_bank(ds)[:,unique];seen={canonical(v) for v in bank}
    ids=[];dist=[];vec=[]
    for e in rec['eval_ids']:
        val=raw[e,unique];tag=canonical(val)
        if tag in seen:continue
        seen.add(tag);ids.append(e);vec.append(val)
        dist.append(np.linalg.norm(bank-val,axis=1).min())
        if len(ids)==8:break
    assert ids and min(dist)>0,(ds,q,d)
    sets=[np.flatnonzero(v) for v in a['masks']];old_ids=list(a['ids'][25:]);keep=[];rem=[];new_indices=[];new=[]
    for i,e in enumerate(ids):
        if e in old_ids:
            j=3+old_ids.index(e);keep.append(a['keep'][:,j]);rem.append(a['remove'][:,j])
        else:
            keep.append(None);rem.append(None);new_indices.append(i);new.append(e)
    start=time.perf_counter();worlds=0
    if new:
        g=game(rec,seed,d);v=np.tile(g.x,(len(new),1));v[:,cols]=raw[np.ix_(new,coord)]
        g.refs=np.vstack([g.refs,v]);g.dx=g.x-g.refs;rr=list(range(25,25+len(new)))
        yl=g.evaluate(sets,rr);yr=g.evaluate(sets,rr,False);worlds=g.rows
        for j,i in enumerate(new_indices):keep[i]=yl[:,j];rem[i]=yr[:,j]
    yl=np.column_stack(keep);yr=np.column_stack(rem);assert yl.shape==(len(sets),len(ids))
    runtime=time.perf_counter()-start
    np.savez_compressed(dest/'native.npz',keep=yl,remove=yr,reference_ids=ids,reference_values=np.asarray(vec),coordinates=unique,masks=a['masks'],cols=cols,events=a['events'],y=a['y'])
    save(dest/'audit.json',dict(dataset=ds,query=q,seed=seed,d=d,new_ids=new,strict_ids=ids,min_distance=float(min(dist)),n_validation_worlds=worlds,extra_seconds=runtime,n_excluded_vectors=len(bank)))
    z=pd.read_csv(orig/'metrics.csv')
    for i,r in z.iterrows():
        j=int(r['index']);s=stats(float(a['y']),np.r_[a['keep'][j,:3],yl[j]],np.r_[a['remove'][j,:3],yr[j]])
        for k in ['unseen','tail','out_var','out_worst']:z.at[i,k]=s[k]
    z.to_csv(dest/'metrics.csv',index=False)
if __name__=='__main__':
    recs={ (r['dataset'],r['query']):r for r in read('COHORT_MANIFEST.json') }
    jobs=[]
    for phase in ['test','wide']:
        for f in sorted((OUT/f'runs/{phase}').glob('*/metrics.csv')):
            ds,q,seed,d=f.parent.name.split('_');jobs.append((recs[ds,int(q)],int(seed),int(d)))
    p.native.queries=p.wiki_index;p.assets();p.native.schedule()
    for s in [11,29,47]:p.native.net_record(s)
    for ds in ['wiki','reddit']:exclusion_bank(ds)
    with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(one,jobs))
    frames=pd.concat([pd.read_csv(f) for f in sorted((OUT/'runs/strict').glob('*/metrics.csv'))],ignore_index=True)
    table('strict_summary.csv',frames.groupby(['dataset','d','method'],as_index=False)[['panel','unseen','tail','out_worst','out_var','suppression','warm_s']].mean())
    table('strict_paired.csv',[dict(dataset=ds,metric=m,method=name,**contrasts(v,m,name)) for ds,v in frames[frames.d==72].groupby('dataset') for name in sorted(set(v.method)-{'P4'}) for m in ['unseen','tail']])
    save('locks/strict_references.json',[read(f) for f in sorted((OUT/'runs/strict').glob('*/audit.json'))])
