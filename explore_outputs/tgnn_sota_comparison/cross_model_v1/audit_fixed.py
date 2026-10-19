"""Independent fresh-model replay and paired summaries, with complete failures."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from engine import HERE, load, inputs, sha256, write_json
from common import verify_copy
import sys
sys.path.insert(0, str(HERE))
from run import ROOT, verify


def paired(a,b):
    diff=np.asarray(a)-np.asarray(b)
    rng=np.random.default_rng(20261018)
    means=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
    return {'mean_delta_pp':float(diff.mean()),'ci95_query_bootstrap_pp':np.quantile(means,[.025,.975]).tolist(),
            'wins':int((diff>1e-6).sum()),'ties':int((abs(diff)<=1e-6).sum()),'losses':int((diff< -1e-6).sum())}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cohort',required=True)
    parser.add_argument('--candidate',default='ours')
    args=parser.parse_args()
    verify()
    verify_copy()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    result={'cohort':args.cohort,'candidate':args.candidate,'cells':{},'max_replay_error':0.,'replayed':0}
    rows=[]
    with torch.no_grad():
        for backbone in ('tgat','tgn'):
            for dataset in ('wikipedia','reddit'):
                name=f'{backbone}_{dataset}'
                cell=ROOT/name
                plan=json.loads((cell/f'{args.cohort}_plan.json').read_text())
                _,_,model,_,checkpoint=load(dataset,backbone)
                assert sha256(checkpoint)==plan['checkpoint_sha256']
                memory=model.memory.memory.clone() if backbone=='tgn' else None
                records={}
                for method in (args.candidate,'qiea','greedy','cody','random'):
                    out=cell/args.cohort/method
                    manifest=json.loads((out/'manifest.json').read_text())
                    assert manifest['status']=='COMPLETE' and len(manifest['results'])==10
                    for path,digest in json.loads((out/'code_lock.json').read_text()).items():
                        assert sha256(path)==digest, path
                    values=[]
                    for case,row in zip(plan['cases'],manifest['results']):
                        assert row['event_id']==int(case['target'][3])
                        removed=row['deleted']
                        assert set(removed).issubset(case['candidates']) and len(set(removed))==len(removed)<=row['native_cap']
                        p0=float(model.get_prob(*inputs(case['target']))[0])
                        p1=float(model.get_prob(*inputs(case['target']),edge_idx_preserve_list=sorted(set(case['candidates'])-set(removed)))[0])
                        error=max(abs(p0-row['p_full']),abs(p1-row['p_deleted']))
                        assert error<1e-6
                        result['max_replay_error']=max(result['max_replay_error'],error)
                        result['replayed']+=1
                        values.append(100*(p0-p1))
                    records[method]={'mean_fidelity_pp':float(np.mean(values)), 'values_pp':values,
                        'cap_mismatch_rows':[r['row_index'] for r in manifest['results'] if not r['matches_common_cap']]}
                if memory is not None: assert torch.equal(memory,model.memory.memory)
                comparisons={method:paired(records[args.candidate]['values_pp'],records[method]['values_pp'])
                             for method in ('qiea','greedy','cody','random')}
                win_all=all(v['mean_delta_pp']>0 for v in comparisons.values())
                result['cells'][name]={'methods':records,'paired':comparisons,'mean_beats_all_four':win_all}
                rows.append('| '+dataset+' | '+backbone.upper()+' | '+' | '.join(f"{records[m]['mean_fidelity_pp']:.4f}" for m in (args.candidate,'qiea','greedy','cody','random'))+' |')
                print(json.dumps({'audited':name,'beats_all':win_all}),flush=True)
    result['mean_beats_all_four_in_all_cells']=all(v['mean_beats_all_four'] for v in result['cells'].values())
    write_json(ROOT/f'{args.cohort}_{args.candidate}_analysis.json',result)
    report=['# Native deletion counterfactual matrix', '',f'Cohort: {args.cohort}; candidate: {args.candidate}. Ten fixed cases per cell.',
            'Metric: 100*(p_full-p_deleted), probability percentage points, higher better.', '',
            '| Dataset | Backbone | Ours | QIEA native | GreeDy native | CoDy adapter | Random native |',
            '|---|---|---:|---:|---:|---:|---:|',*rows,'',
            f"Mean beats all four in all cells: **{result['mean_beats_all_four_in_all_cells']}**.",
            f"Independent replay: {result['replayed']} explanations; max probability error {result['max_replay_error']}.",'',
            'TGN uses the original frozen checkpoint memory; no historical memory rollout. CoDy uses official search plus the disclosed QIEA/cap adapter. Random is best-of-500, not a SOTA method.',
            'GreeDy preserves its original rounded budget; mismatched rows below prevent an exact equal-cap claim. Surrogate evaluations are additional computation, not free model calls.',
            'Ten query-bootstrap intervals are preliminary and not evidence of general SOTA superiority. Development means cannot be treated as independent confirmation.','']
    for name,cell in result['cells'].items():
        report += [f'## {name}',f"GreeDy cap mismatch rows: {cell['methods']['greedy']['cap_mismatch_rows']}",'']
        for method,stats in cell['paired'].items():
            report.append(f"- vs {method}: {stats['mean_delta_pp']:+.4f} pp; 95% CI {stats['ci95_query_bootstrap_pp']}; W/T/L {stats['wins']}/{stats['ties']}/{stats['losses']}.")
        report.append('')
    (ROOT/f'{args.cohort}_{args.candidate}_REPORT.md').write_text('\n'.join(report)+'\n')

if __name__=='__main__': main()
