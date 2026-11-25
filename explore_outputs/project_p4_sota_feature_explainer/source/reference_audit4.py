"""Value-overlap audit across phases, on each independent target's eligible coordinates."""
from core4 import *
from concurrent.futures import ProcessPoolExecutor
def key(row):
    a=np.asarray(row,dtype=np.float64).copy();a[a==0]=0.
    return a.tobytes()
def main():
    recs=read('COHORT_MANIFEST.json'); used=read('REFERENCE_MANIFEST.json')['contexts'];checked=[]
    for ds in ['wiki','reddit']:
        x=p.raw(ds)
        earlier=[r for r in recs if r['dataset']==ds and r['split']!='test']
        prior_ids=set(i for r in earlier for i in r['fit_ids'])
        for c in used:
            if c['dataset']==ds and c['phase'] not in ['test','wide']:prior_ids.update(i for i in c['ids'] if i>=0)
        prior_rows=np.array(x[sorted(prior_ids)],dtype=float)
        earlier_means=np.array([np.array(x[r['fit_ids']],dtype=float).mean(0) for r in earlier])
        bank=np.vstack([prior_rows,earlier_means])
        for r in recs:
            if r['dataset']!=ds or r['split']!='test':continue
            q=r['query'];seed=11 if ds=='wiki' else 0
            for width,phase in [(72,'test'),(8,'test'),(96,'wide')]:
                f=OUT/f'runs/{phase}/{ds}_{q}_{seed}_{width}/native.npz'
                if not f.exists():continue
                a=np.load(f);coords=np.unique(a['cols']%172);seen={key(v) for v in bank[:,coords]}
                ids=a['ids'][25:];prior_fit=[bool(key(x[i,coords]) in seen) for i in ids]
                checked.append(dict(dataset=ds,query=q,d=width,heldout_count=len(ids),previously_observed=int(sum(prior_fit)),overlap_ids=' '.join(str(int(i)) for i,k in zip(ids,prior_fit) if k),previous_rows=len(bank)))
    table('cross_phase_reference_values.csv',checked)
if __name__=='__main__':main()
