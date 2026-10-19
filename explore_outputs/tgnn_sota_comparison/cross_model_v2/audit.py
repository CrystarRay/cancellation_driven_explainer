"""Audit v2 without reselecting the final method from confirmation outcomes."""
from pathlib import Path
import sys,json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cross_model_v1'))
from engine import load,inputs,sha256,write_json
from common import verify_copy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'runs/qiea_cross_model_v2'
OLD=HERE.parent/'runs/qiea_cross_model_v1'


def paired(a,b):
    d=np.asarray(a)-np.asarray(b)
    rng=np.random.default_rng(20261018)
    means=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)
    return {'delta_pp':float(d.mean()),'ci95_pp':np.quantile(means,[.025,.975]).tolist(),
            'wins':int((d>1e-6).sum()),'ties':int((abs(d)<=1e-6).sum()),'losses':int((d< -1e-6).sum())}


def main():
    for filename in ['source_lock.json','plans_lock.json']:
        for p,digest in json.loads((ROOT/filename).read_text()).items():assert sha256(p)==digest,p
    verify_copy()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    output={'status':'PASS','replayed':0,'max_replay_error':0.,'cohorts':{}}
    for cohort in ['development','confirmation']:
        baseline=json.loads((OLD/f'{cohort}_corrected_analysis.json').read_text())
        cells={}
        for name in ['tgat_wikipedia','tgat_reddit','tgn_wikipedia','tgn_reddit']:
            backbone,dataset=name.split('_')
            planfile=ROOT/name/f'{cohort}_plan.json'
            assert sha256(planfile)==sha256(OLD/name/f'{cohort}_plan.json')
            plan=json.loads(planfile.read_text())
            directory=ROOT/name/cohort/'corrected'
            manifest=json.loads((directory/'manifest.json').read_text())
            assert manifest['status']=='COMPLETE' and len(manifest['results'])==10
            for p,digest in json.loads((directory/'code_lock.json').read_text()).items():assert sha256(p)==digest,p
            _,_,model,_,checkpoint=load(dataset,backbone)
            assert sha256(checkpoint)==plan['checkpoint_sha256']
            memory=model.memory.memory.clone() if backbone=='tgn' else None
            values=[]; costs=[]; stages=[]
            with torch.no_grad():
                for case,row in zip(plan['cases'],manifest['results']):
                    assert row['event_id']==int(case['target'][3])
                    deleted=row['deleted']
                    assert set(deleted).issubset(case['candidates']) and len(deleted)==len(set(deleted))<=case['qiea_budget']
                    p0=float(model.get_prob(*inputs(case['target']))[0])
                    p1=float(model.get_prob(*inputs(case['target']),edge_idx_preserve_list=sorted(set(case['candidates'])-set(deleted)))[0])
                    err=max(abs(p0-row['p_full']),abs(p1-row['p_deleted']))
                    assert err<1e-6
                    output['max_replay_error']=max(output['max_replay_error'],err)
                    output['replayed']+=1
                    values.append(100*(p0-p1))
                    chosen=json.loads((directory/f"selection_{row['row_index']:02d}.json").read_text())
                    assert chosen['native_full_calls']<=500
                    assert chosen['refinement']['surrogate_unique_sets']<=60000
                    stages.append(len(chosen['mechanism_search']['trace']))
                    assert stages[-1]==case['qiea_budget']
                    costs.append({'native_full_calls':chosen['native_full_calls'],
                         'native_first_layer_batch_calls':chosen['native_first_layer_batch_calls'],
                         'surrogate_top_layer_instances':chosen['surrogate_top_layer_instances'],
                         'seconds':row['seconds']})
            if memory is not None:assert torch.equal(memory,model.memory.memory)
            comparisons={m:paired(values,v['values_pp']) for m,v in baseline['cells'][name]['methods'].items()}
            wins=all(comparisons[m]['delta_pp']>0 for m in ['qiea','greedy','cody','random'])
            cells[name]={'mean_fidelity_pp':float(np.mean(values)),'values_pp':values,
                'paired':comparisons,'mean_beats_all_four':wins,'costs':costs,'cardinalities_reached':stages,
                'baselines':baseline['cells'][name]['methods']}
            print(json.dumps({'cohort':cohort,'cell':name,'audited':True,'beats_all_four':wins}),flush=True)
        output['cohorts'][cohort]={'cells':cells,'mean_beats_all_four_in_all_cells':all(c['mean_beats_all_four'] for c in cells.values())}
    write_json(ROOT/'analysis.json',output)
    report=['# Native counterfactual cross-model search extension','',
        'v2 changes surrogate budget allocation by deletion cardinality; all native models and baseline results are shared with v1. Only deletion on CF-existing positives. Fidelity = 100*(p_full-p_deleted), probability percentage points; higher is better.','',
        'Both versions and both cohorts are reported. v2 was motivated by development failures and early budget exhaustion before v1 confirmation comparisons were read. Multiple versions are evaluated on the same fixed confirmation sample; do not select the best by this table and call it an untouched confirmation result. No targets were replaced or redrawn.','']
    for cohort,co in output['cohorts'].items():
        report += [f'## {cohort} (10 fixed queries per cell)','',
            '| Dataset | Model | Ours v2 | Ours corrected v1 | QIEA | GreeDy | CoDy adapter | Random |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for name,c in co['cells'].items():
            backbone,dataset=name.split('_')
            vals=[c['mean_fidelity_pp']]+[c['baselines'][m]['mean_fidelity_pp'] for m in ['corrected','qiea','greedy','cody','random']]
            report.append('| '+dataset+' | '+backbone.upper()+' | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
        report += ['',f"All four cells beat all four baselines in mean: **{co['mean_beats_all_four_in_all_cells']}**.",'']
        for name,c in co['cells'].items():
            report.append(f"- {name}: GreeDy original-round cap differs on rows {c['baselines']['greedy']['cap_mismatch_rows']}.")
            for method,p in c['paired'].items():
                report.append(f"  - vs {method}: {p['delta_pp']:+.4f} pp, 95% query-bootstrap CI {p['ci95_pp']}, W/T/L {p['wins']}/{p['ties']}/{p['losses']}.")
        report.append('')
    report += ['## Audit and boundaries','',
        f"Fresh-model native replay PASS: {output['replayed']} v2 explanations; max probability error {output['max_replay_error']}.",
        'All v2 cases reach every deletion cardinality within the original 50k initial surrogate-set budget. Full native selection queries remain <=500 including empty/singletons; native correction allows <=60k total unique surrogate sets. Additional partial model computations mean this is not an equal-FLOP/time comparison with QIEA500 iterations.',
        'TGN uses QIEA native checkpoint memory with updates disabled; no memory-trajectory replay. Native batch-coupled attention semantics retained. CoDy is official search plus QIEA candidate/cap adapter. Random is a best-of-500 control, not a SOTA explainer.',
        'Native GreeDy retains rounded budgets; comparisons are not strictly equal-cap on flagged cases. No cross-model mechanism ablation at matched native-query budgets was added. No stable superiority or verified novelty claim.','']
    (ROOT/'REPORT.md').write_text('\n'.join(report)+'\n')
    write_json(ROOT/'execution.json',{'status':'COMPLETE','audit':'PASS','jobs':[26588,26589,26590,26591],
        'target_met':output['cohorts']['confirmation']['mean_beats_all_four_in_all_cells'],
        'development_target_met':output['cohorts']['development']['mean_beats_all_four_in_all_cells']})

if __name__=='__main__':main()
