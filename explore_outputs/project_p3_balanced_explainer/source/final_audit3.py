"""Mechanical completeness, native mask integrity, stage costs and proposal accounting."""
from common3 import *
import re,ast
def main():
    docs='REPORT RESEARCH_TREE PROTOCOL P2_REPRODUCTION OBJECTIVES CANCELLATION_DIAGNOSTICS BRANCH_A_KEEP_REMOVE BRANCH_B_CANCELLATION BRANCH_C_REFERENCES BRANCH_D_DISCRETE_SEARCH BRANCH_E_MASKS BRANCH_F_COMPUTATION BRANCH_TOURNAMENT COMPONENT_COMBINATION METHOD_REFINEMENT PRUNING_PLAN PRUNING_RESULTS FINAL_PRUNED_ALGORITHM ALGORITHM THEORY SOTA_COMPARISON SUFFICIENCY_RESULTS COMPREHENSIVENESS_RESULTS REFERENCE_GENERALIZATION FIDELITY_COST_FRONTIER NUMERICAL_VALIDATION COMPUTE_COST INDEPENDENT_CONFIRMATION FAILURE_ANALYSIS REPRODUCE'.split()
    for name in docs:
        body=(OUT/(name+'.md')).read_text()
        for target in re.findall(r'\]\(([^)]+)\)',body):assert (OUT/target).exists(),(name,target)
    from PIL import Image
    imgs=list((OUT/'figures').glob('*.png'));assert len(imgs)==19
    for path in imgs:
        with Image.open(path) as im:im.verify()
    for src in (OUT/'source').glob('*.py'):ast.parse(src.read_text())
    f=read('locks/freeze.json');assert all(digest(OUT/'source'/k)==h for k,h in f['code'].items())
    df=pd.read_csv(OUT/'tables/all_observations.csv');cost=[]
    for phase,z in df.groupby('phase'):
        key=['dataset','query','seed','method'];ranked=z.method.isin(['gradient','midpoint','ig','ablation','owen'])
        counted=pd.concat([z[~ranked],z[ranked].drop_duplicates(key)])
        unique_verify=0
        for path in (OUT/'runs'/phase).glob('*/native.npz'):
            with np.load(path) as a:unique_verify+=22*len(a['masks'])
        cost.append(dict(phase=phase,selection_worlds=counted.worlds.sum(),backward_calls=counted.backwards.sum(),selection_seconds_summed_jobs=counted.seconds.sum(),verification_worlds=unique_verify,peak_worker_rss_kib=z.rss.max()))
    pd.DataFrame(cost).to_csv(OUT/'tables/phase_cost.csv',index=False)
    probes=[]
    for path in (OUT/'runs/prune').glob('*/metrics.csv'):
        df0=pd.read_csv(path);a=np.load(path.parent/'native.npz');tr=read(path.parent/'traces.json');y=float(a['y'])
        for row in df0[df0.method=='full'].to_dict('records'):
            tt=tr[f"full.{row['k']}"]['trace'];winner=np.flatnonzero(a['masks'][row['index']]);vals=[]
            for j,t in enumerate(tt):
                err=abs(y-np.array(t['keep_logits'])).mean();s=(1 if y>=0 else -1)*(y-np.array(t['remove_logits']));v=err+max(0.,floor(row['dataset'])-s.min());vals.append(v)
            for j,t in enumerate(tt):
                step=0 if t['stage']==0 else sum(u['stage']==t['stage'] for u in tt[:j])+1
                tp=t['proposal'] if t['stage']==0 else 'exchange_'+str(step)
                probes.append(dict(dataset=row['dataset'],query=row['query'],k=row['k'],kind=tp,stage=t['stage'],improved=int(j==0 or vals[j]<min(vals[:j])),unique_final=int(vals[j]<min(vals[:j]+vals[j+1:])),native_worlds=6,won=int(np.array_equal(np.sort(t['mask']),winner))))
    pd.DataFrame(probes).to_csv(OUT/'tables/proposal_pruning.csv',index=False)
    write('tables/final_audit.json',dict(markdown_files=len(docs),scientific_figures=len(imgs),frozen_sources=len(f['code']),links='verified',raw_contexts=len(list((OUT/'runs/test').glob('*/metrics.csv'))),pruning_operations=len(f['history'])))
    s=read('RESEARCH_STATE.json')
    # Preserve attempt sequence in the human-readable tree even though JSON stores one current node per ID.
    s['G1']['result']='A_soft ranked first among new policies. The first retention-based screen admitted no complement.'
    s['G2']['result']='The repaired three-arm comparison rejected soft search plus double swaps.'
    ordered=['G0',*list('ABCDEF'),'G1','G2.screen','G2','G3','G4','G5','G6','G7']
    write('RESEARCH_STATE.json',{n:s[n] for n in ordered})
    (OUT/'RESEARCH_TREE.md').write_text('# Executed research tree\n\n'+ '\n\n'.join(f"**{n} · {s[n]['decision']}**  {s[n]['result']}" for n in ordered)+'\n\n[Complete first-pass record](tables/first_controller.json) · [Machine-readable evidence](RESEARCH_STATE.json)\n')
    for name,note in [('COMPUTE_COST','[Actual benchmark stage costs after cross-budget credit reuse](tables/phase_cost.csv). These counts exclude supplementary diagnostics, early combination attempts and serving repetitions.'),('PRUNING_RESULTS','[Proposal-family evaluation counts, incumbent improvements and unique winners](tables/proposal_pruning.csv). Each evaluated proposal cost six worlds. All single swaps were forecast on CPU before selective replay.')]:
        path=OUT/(name+'.md');body=path.read_text()
        if note not in body:path.write_text(body+'\n'+note+'\n')
if __name__=='__main__':main()
