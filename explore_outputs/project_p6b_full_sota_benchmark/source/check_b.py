"""Final coverage, integrity and replay contract. Run after creating the study tables."""
from common_b import *
from check6 import verify_code
def check():
    verify_code()
    for path,sha in read('locks/protocol.json').items():assert c.digest(OUT/path)==sha,path
    z=pd.read_csv(OUT/'tables/settings.csv')
    for phase,total in [('main',512),('fresh',32)]:
        x=z[z.phase==phase]
        for name in ['P6','P2','ordinary','ig','wrap_ig','author8','wrap_author8']:
            assert len(x[x.method==name])==total,(phase,name)
    for m in ['P4','gradient','midpoint','ablation','kernel','mask','random_top','structural','recency','wrap_ablation','wrap_gradient','perm1','perm2','perm4','perm_guided','ig64','wrap_ig64']:
        assert len(z[(z.phase=='main')&(z.method==m)])==512,m
    for row in z[z.method=='P6'].itertuples():assert (row.worlds,row.back,row.grad_rows,row.verify_worlds)==(18,1,3,22)
    # Main donor bank previously audited against P2-P5; independently check fresh vectors at both projection and pool.
    for phase in ('main','fresh'):
        for r in rows(phase):
            ds=r['dataset'];panel=(orig.refs() if phase=='main' else newr())[ds,r['query']]
            assert set(panel['fit'])<=set(r['fit_ids']) and set(panel['unseen'])<=set(r['eval_ids'])
            assert max(r['fit_ids']+panel['unseen'])<r['query']
    for ds in DS:
        allr=orig.get('locks/cohorts.json')+old.read('QUERY_COHORTS.json')+read('locks/fresh.json')
        prior=orig.get('locks/references.json')+old.read('REFERENCE_MANIFEST.json');raw=p.raw(ds)
        ids={i for rr in allr if rr['dataset']==ds for i in rr['fit_ids']}|{i for rr in prior if rr['dataset']==ds for i in rr['unseen']}
        bank=np.vstack([exclusion_bank(ds),raw[list(ids)],*[raw[rr['fit_ids']].astype(float).mean(0)[None] for rr in allr if rr['dataset']==ds]])
        past={(rr['source'],rr['destination']) for rr in allr if rr['dataset']==ds and rr['split']!='fresh'}
        for r in rows('fresh'):
            if r['dataset']!=ds:continue
            assert (r['source'],r['destination']) not in past
            cc=np.unique(np.array(frame(r)['1152']['cols'])%172);donors=newr()[ds,r['query']]['unseen']
            assert not {canonical(x) for x in raw[donors][:,cc]}&{canonical(x) for x in bank[:,cc]}
    numer=pd.read_csv(OUT/'tables/numerical.csv')
    assert (numer[numer.dataset=='wiki'].max_archive_error.dropna()<2e-8).all()
    assert (numer[numer.dataset=='reddit'].max_archive_error.dropna()<2e-5).all()
    assert not z[['panel','unseen','absolute','suppression']].isna().any().any()
    for name in ['greedy','owen','paths','core','medium','ig64']:
        assert len(list((OUT/'runs/main').glob('*/'+name+'/metrics.csv')))==128
    assert len(list((OUT/'runs/main').glob('*/high/attempts.json')))==16
    required='RESEARCH_STATE.json BENCHMARK_PROTOCOL.md BASELINE_COMPLETION_MATRIX.md FROZEN_P6_AUDIT.md NUMERICAL_VALIDATION.md SOTA_REPRODUCTION.md OWEN_QUALIFICATION.md IG_QUALIFICATION.md SINGLETON_ABLATION.md GREEDY_SEARCH.md MASK_OPTIMIZATION.md ATTRIBUTION_RANKING_RESULTS.md OBJECTIVE_MATCHED_SEARCH.md MATCHED_COST_RESULTS.md IN_PANEL_FIDELITY.md UNSEEN_REFERENCE_FIDELITY.md COMPREHENSIVENESS.md FIDELITY_COST_FRONTIER.md STATISTICAL_COMPARISONS.md P6_WIN_LOSS_MATRIX.md COMPUTE_COST.md FAILURE_ANALYSIS.md REPORT.md REPRODUCE.md'.split()
    import re
    for name in required:
        file=OUT/name
        assert file.stat().st_size>150,name
        if file.suffix=='.md':
            for ref in re.findall(r'\]\(([^)]+)\)',file.read_text()):
                if '://' not in ref:assert (OUT/ref.split('#')[0]).exists(),(name,ref)
    for dataset in DS:
        for letter in 'ABCDE':assert (OUT/f'tables/{dataset}_table_{letter}.csv').stat().st_size>100
    assert len(pd.read_csv(OUT/'tables/cold_native.csv'))==48
    assert len(pd.read_csv(OUT/'tables/ig_completeness.csv'))==128
    from PIL import Image
    for i in range(1,21):
        with Image.open(OUT/f'figures/{i:02}.png') as im:im.verify()
    print('All frozen hashes, registered settings, numerical results, donors, branch attempts and 20 figures passed.')
if __name__=='__main__':init();check()
