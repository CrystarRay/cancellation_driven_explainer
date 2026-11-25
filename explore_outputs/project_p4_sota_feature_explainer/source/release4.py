"""Verify the artifact package, traceability and frozen numerical outputs."""
from core4 import *
import re, subprocess, platform, importlib.metadata
from PIL import Image
from explainer4 import TemporalFeatureExplainerP4
def main():
    lock=read('locks/freeze.json'); models=read('CHECKPOINT_MANIFEST.json');recs=read('COHORT_MANIFEST.json')
    for filename,h in lock['source'].items():assert digest(OUT/'source'/filename)==h
    for f,key in [('PROTOCOL.md','protocol'),('COHORT_MANIFEST.json','cohorts')]:assert digest(OUT/f)==lock[key]
    for model in [*models['wikipedia'].values(),models['reddit']]:assert digest(model['path'])==model['sha256']
    for ds in ['wiki','reddit']:
        rs=[r for r in recs if r['dataset']==ds];assert len(rs)==len(set(r['query'] for r in rs))==28
        assert len(set((r['source'],r['destination']) for r in rs))==28
        banks={phase:set(i for r in rs if r['split']==phase for i in r['eval_ids']) for phase in {r['split'] for r in rs}}
        assert all(not banks[a]&banks[b] for a,b in combinations(banks,2))
    for f in (OUT/'examples').glob('*.json'):
        e=read(f);ds=e['dataset'];q=e['query_id'];seed=e['seed'];k=e['feature_budget']
        folder=OUT/f'runs/test/{ds}_{q}_{seed}_72';native=np.load(folder/'native.npz');z=pd.read_csv(folder/'metrics.csv');r=z[(z.method=='P4')&(z.k==k)].iloc[0]
        idx=int(r['index']);sel=native['cols'][native['masks'][idx]]
        assert [(native['events'][col//172],col%172) for col in sel]==[(feat['event_id'],feat['feature_index']) for feat in e['selected_features']]
        assert np.allclose(native['keep'][idx],e['retention_results']['keep_logits'],atol=1e-8 if ds=='wiki' else 2e-5,rtol=0)
    for kw in [dict(feature_budget=7),dict(dataset='unknown'),dict(compute_budget=18)]:
        try:TemporalFeatureExplainerP4(**kw)
        except ValueError:pass
        else:raise AssertionError(kw)
    obs=pd.read_csv(OUT/'tables/observations.csv');tested=obs[(obs.phase=='test')&(obs.d==72)]
    key=['query','dataset','seed','k'];a=tested[tested.method=='P4'].set_index(key);b=tested[tested.method=='unpruned'].set_index(key)
    assert len(a)==192 and (a['index']==b['index']).all() and ((b.worlds-a.worlds)==3).all()
    assert (a.verification==22).all() and (a.backwards==1).all()
    strict=read('locks/strict_references.json')
    assert len(strict)==64 and all(len(r['strict_ids'])==8 and r['min_distance']>0 for r in strict)
    assert not pd.read_csv(OUT/'tables/prune_recheck.csv').groupby('candidate').passes.all().any()
    figures=list((OUT/'figures').glob('*.png'));assert len(figures)==20
    for f in figures:
        with Image.open(f) as pic:assert min(pic.size)>=450;pic.verify()
    for f in OUT.glob('*.md'):
        for path in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            if '://' not in path and not path.startswith('#'):assert (OUT/path.split('#')[0]).exists(),(f,path)
    hardware=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.machine())
    src={str(f.relative_to(OUT)):digest(f) for f in sorted((OUT/'source').glob('*.py'))}
    deps={}
    for prior in ['project_p3_balanced_explainer','project_p2_multibranch','sota_feature_explainer_research','scalable_joint_feature_h1','agop_historical_explainer_s4']:
        deps[prior]={f.name:digest(f) for f in sorted((OUT.parent/prior/'source').glob('*.py'))}
    save('locks/release.json',dict(repository_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=OUT,text=True).strip(),sources=src,reused_sources=deps,frozen=lock['utc'],cpu=hardware,software={x:importlib.metadata.version(x) for x in ['torch','numpy','pandas','scipy','matplotlib','shap']},primary_cases=len(a),pruned_world_saving=int((b.worlds-a.worlds).sum()),figures=len(figures),validation='passed'))
    node('G7','COMPLETE','The frozen historical explainer and scientific results are reproducible.','Release checks passed on four model hashes, all main pruned selections and twenty figures. Registered superiority over P2 was not established.','archive',evidence='locks/release.json')
    states=read('RESEARCH_STATE.json')
    mapping={'G0':'qual','G1':'dev','A':'dev','B':'dev','C':'dev','D':'dev','E':'dev','F':'dev','G2':'select','G3.combine':'combine','G3':'refine','G4':'prune','G5':'freeze','G6':'test','G7':'test'}
    for n,s in states.items():
        ph=mapping[n];source_phase='combine' if ph=='refine' else ph
        subset=obs[obs.phase==ph]
        if n in 'ABCDEF' and len(n)==1:
            sel=subset.method.str.startswith(n+'_') if n!='F' else subset.method.str.startswith('wrap_')|subset.method.isin(['owen','ig','ablation','kernel','gradient','midpoint','owen_panel'])
            subset=subset[sel]
        s.update(cohort={ds:[r['query'] for r in recs if r['split']==source_phase and r['dataset']==ds] for ds in ['wiki','reddit']},code_manifest='locks/release.json',frozen_policy_sha256=digest(OUT/'locks/freeze.json'),phase=ph,
            references='Fitting 25 earlier values, three common native panel rows, up to eight distinct held-out rows. REFERENCE_MANIFEST.json identifies all values.',
            primary_metric='Mean absolute native keep discrepancy on common panel',secondary_metrics=['worst panel','unseen mean and upper tail','signed factual-class suppression','absolute removal','end-to-end latency'],
            numerical_validation='tables/qualification.json; independent replay, cardinality and reference audit',
            uncertainty='Small development cohorts descriptive; final paired and two-link bootstrap in tables/paired.csv',
            retry_count=1 if n=='G3' else 0)
        if len(subset):
            s.update(variants=sorted(subset.method.unique()),feature_budgets=sorted(map(int,subset.k.unique())),selection_worlds_standalone_sum=int(subset.worlds.sum()),selection_seconds_standalone_sum=float(subset.select_s.sum()),baselines='Common measured-gradient exchange, P/P2/P3 and stage roster in source/runner4.py',actual_cost_table='tables/actual_verification.csv')
        if n=='G1':
            s.update(cohort={ds:sorted(map(int,pd.read_csv(OUT/'tables/initial_regret.csv').query('dataset==@ds')['query'].unique())) for ds in ['wiki','reddit']},feature_budgets=[2,3,4,5],variants=['P','P2','P3','gradient','owen','greedy','backward'],exact_costs='runs/exact_initial/*/oracle.json')
            for k in ['selection_worlds_standalone_sum','selection_seconds_standalone_sum']:s.pop(k,None)
    states['G4']['reduced_policy_audit']='tables/prune_recheck.csv'
    states['G6']['supplemental_cross_cohort_verification']={'queries':'same frozen tests','algorithm_changes':0,'strict_donor_manifest':'locks/strict_references.json','extra_verification_worlds':sum(r['n_validation_worlds'] for r in strict),'paired_table':'tables/strict_paired.csv'}
    save('RESEARCH_STATE.json',states)
    tree=OUT/'RESEARCH_TREE.md'
    tree.write_text(tree.read_text()+'\n**Release audits**  All five remaining deletions failed on the reduced policy in the pruning cohort. Cross-cohort value exclusion on the frozen selections used eight fresh eligible reference vectors per game. [Pruning](tables/prune_recheck.csv) · [Paired donor results](tables/strict_paired.csv)\n')
    print('PASS: four checkpoint hashes, frozen sources, two sample API selections, 192 paired pruned masks, 576 saved selection worlds, 20 figures and report links.')
if __name__=='__main__':main()
