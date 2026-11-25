"""Validate released artifacts and collect reproducibility metadata without model selection."""
from common3 import *
import platform,subprocess
from itertools import combinations
def main():
    z=pd.read_csv(OUT/'tables/addresses.csv');rows=[]
    for (q,k),g in z[z.dataset=='wiki'].groupby(['query','k']):
        for a,b in combinations([11,29,47],2):
            sa=set(map(tuple,g[g.seed==a][['event','j']].to_numpy()));sb=set(map(tuple,g[g.seed==b][['event','j']].to_numpy()));rows.append(dict(query=q,k=k,a=a,b=b,jaccard=len(sa&sb)/len(sa|sb)))
    pd.DataFrame(rows).to_csv(OUT/'tables/seed_stability.csv',index=False)
    software=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,python_path=sys.executable,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=OUT,text=True).strip(),prior_sources={f.name:digest(f) for f in (P2/'source').glob('*.py')})
    write('locks/software.json',software)
    freeze=read('locks/freeze.json');assert freeze['cohort_hash']==digest(OUT/'locks/cohorts.json')
    for name,h in freeze['code'].items():assert digest(OUT/'source'/name)==h
    assert digest(OUT/'PROTOCOL.md')==freeze['protocol']
    prior={(r['dataset'],r['query']) for r in p.queries()};recs=read('locks/cohorts.json')
    assert not prior&{(r['dataset'],r['query']) for r in recs}
    for ds in ('wiki','reddit'):
        groups=[{e for r in recs if r['split']==ph and r['dataset']==ds for e in r['eval_ids']} for ph in ('qual','dev','tournament','combine','prune','test')]
        assert all(not (a&b) for a,b in combinations(groups,2))
    for ex in (OUT/'examples').glob('*.json'):
        v=read(ex);assert sum(v['selected_mask'])==len(v['selected_features'])==v['feature_budget']
        assert v['verification_worlds']==22 and v['forward_evaluations']==v['selection_worlds']+22
    orig=pd.read_csv(P2/'tables/test_summary.csv');v=orig[orig.method=='final'].set_index('dataset');assert abs(v.loc['wiki','out_mean']-.07129)<1e-5 and abs(v.loc['reddit','out_mean']-.05291)<1e-5
    write('tables/release_checks.json',dict(checks=['frozen code hashes','disjoint P2 and P3 queries','disjoint donor-ID buckets across stages','call and cardinality checks','P2 published summary'],original_p2=v[['in_worst','out_mean','feasible']].to_dict('index')))
if __name__=='__main__':main()
