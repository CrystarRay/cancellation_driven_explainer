"""Numerical contract tests and content-addressed release checks."""
from common6 import *
from api6 import TemporalFeatureExplainerP6
from PIL import Image
import re
def verify_code():
    lock=get('locks/freeze.json')
    for name,digest in lock['sources'].items():assert c.digest(ROOT/'source'/name)==digest,name
    for name,digest in lock['assets'].items():assert c.digest(ROOT/name)==digest,name
    for name,digest in lock['p4'].items():assert c.digest(old.P4/'source'/name)==digest,name
def api_tests():
    init();rows=[]
    for ds in DS:
        sd=11 if ds=='wiki' else 0
        # Exercise one registered case and one previously enrolled P5-only query.
        for registry in ['P6','P5']:
            records=get('locks/cohorts.json') if registry=='P6' else old.read('QUERY_COHORTS.json')
            rec=next(r for r in records if r['dataset']==ds and r['split']=='test');q=rec['query']
            pool=(pools() if registry=='P6' else enroll5.pools())[ds,q]['1152']
            panels=refs()[ds,q] if registry=='P6' else next(v for v in old.read('REFERENCE_MANIFEST.json') if v['dataset']==ds and v['query']==q)
            addr=[(pool['events'][i//172],i%172) for i in pool['cols']]
            history=dict(addresses=addr,fit_ids=rec['fit_ids'],fit_reference_ids=panels['fit'],unseen_ids=panels['unseen'])
            ex=TemporalFeatureExplainerP6(ds,sd,8,1152)
            aa=ex.explain(q,history);bb=ex.explain(q,history,evaluate_unseen=False)
            assert aa['selected_features']==bb['selected_features'] and aa['selection_worlds']==bb['selection_worlds']==18
            assert aa['verification_worlds']==22 and bb['verification_worlds']==6
            if registry=='P6':
                standard=ex.explain(q)
                assert np.array_equal(aa['selected_mask'],standard['selected_mask']) and np.allclose(aa['removal_results']['remove_logits'],standard['removal_results']['remove_logits'],rtol=0,atol=2e-5)
            bad=dict(history,addresses=[addr[0]]*len(addr))
            try:ex.explain(q,bad)
            except ValueError:pass
            else:raise AssertionError('Duplicate addresses accepted')
            rows.append(dict(dataset=ds,query=q,registry=registry,features=aa['feature_budget'],worlds=aa['selection_worlds'],panel=aa['retention_results']['panel_mean']))
    table('api_tests.csv',rows)
def audit():
    verify_code();tests=pd.read_csv(ROOT/'tables/test.csv');w=tests[tests.method=='P6']
    assert len(w)==512 and w.worlds.eq(18).all() and w.back.eq(1).all() and w.grad_rows.eq(3).all()
    assert w.groupby(['dataset','d','k','seed'])['query'].nunique().eq(16).all()
    for ds in DS:
        rr=[r for r in get('locks/cohorts.json') if r['dataset']==ds]
        assert len({r['query'] for r in rr})==len(rr)==28
        raw=p.raw(ds);pp=[r for r in old.read('QUERY_COHORTS.json') if r['dataset']==ds];prior=[r for r in old.read('REFERENCE_MANIFEST.json') if r['dataset']==ds]
        block=set(v for r in rr+pp for v in r['fit_ids'])|{i for r in prior for i in r['unseen']}|{i for r in rr if r['split']!='test' for i in refs()[ds,r['query']]['unseen']}
        bank=np.vstack([exclusion_bank(ds),raw[list(block)],*[np.asarray(raw[r['fit_ids']],float).mean(0)[None] for r in rr+pp]])
        for r in rr:
            if r['split']!='test':continue
            for d in [576,1152]:
                cc=np.unique(np.array(pools()[ds,r['query']][str(d)]['cols'])%172)
                projected={canonical(x) for x in bank[:,cc]}
                held={canonical(raw[i,cc]) for i in refs()[ds,r['query']]['unseen']}
                assert len(held)==8 and not held&projected
    figs=sorted((ROOT/'figures').glob('*.png'));assert len(figs)==20
    for f in figs:
        with Image.open(f) as img:img.verify()
    for md in ROOT.glob('*.md'):
        for ref in re.findall(r'\]\(([^)\s]+)\)',md.read_text()):
            if '://' not in ref:assert (ROOT/ref).exists(),(md,ref)
def main():
    if '--check' in sys.argv:
        for k,h in get('locks/release.json').items():assert c.digest(ROOT/k)==h,k
        audit();print('Verified release hashes, figures, four checkpoint cohorts and strict unseen projections.');return
    verify_code();api_tests();audit()
    node('G8','COMPLETE','Delivered tested callable, historical IDs, native outcomes, all six branch evaluations, locked configuration, pruning, independent comparisons and twenty empirical figures.',['REPORT.md','REPRODUCE.md','tables/api_tests.csv'])
    files=sorted(f for f in ROOT.rglob('*') if f.is_file() and not {'logs','__pycache__'}&set(f.relative_to(ROOT).parts) and f.name!='release.json')
    put('locks/release.json',{str(f.relative_to(ROOT)):c.digest(f) for f in files});print('Released',len(files),'files.')
if __name__=='__main__':main()
