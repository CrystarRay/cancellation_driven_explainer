"""Analyze the fixed new-target aggregation comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run_fresh import SEED, locked, sha256_file, write_json, spearman


def main(output):
    out=Path(output); plan=locked(out)
    scored=json.loads((out/'scores.json').read_text()); evaluated=json.loads((out/'evaluation.json').read_text()); audit=json.loads((out/'audit.json').read_text())
    if not audit['passed'] or audit['evaluation_sha256']!=sha256_file(out/'evaluation.json'):
        raise RuntimeError('Passing native audit missing or stale')
    if evaluated['scores_sha256']!=sha256_file(out/'scores.json'): raise RuntimeError('Scores changed after evaluation')
    inventory=json.loads((out/'target_inventory.json').read_text())
    ids={c['target']['event_id'] for c in plan['cases']}
    if ids & set(inventory['excluded_ids']) or ids & set(plan['previous_development_targets']): raise RuntimeError('Target exclusion failed')
    methods=['gradient','mean_gradient','mean_abs_gradient','agop_diagonal']; flat=[]; chosen_sets=0
    for scores,case in zip(scored['cases'],evaluated['cases'],strict=True):
        if scores['event_id']!=case['event_id'] or scores['events']!=case['events']: raise RuntimeError('Query/candidate mismatch')
        g=np.array(scores['context_gradients'])
        reference={'gradient':abs(np.array(scores['gradient'])), 'mean_gradient':abs(g.mean(axis=0)),
                   'mean_abs_gradient':abs(g).mean(axis=0), 'agop_diagonal':(g**2).mean(axis=0)}
        lookup={tuple(r['deleted']):r['logit'] for r in case['native_sets']}
        effects=np.array([abs(lookup[()]-lookup[(e,)]) for e in scores['events']])
        for metric in case['metrics']:
            method=metric['method']; values=scores['scores'][method][0]
            np.testing.assert_allclose(values,reference[method],atol=1e-12,rtol=0)
            correlation=spearman(values,effects)
            if correlation is not None and abs(correlation-metric['spearman'])>1e-12: raise RuntimeError('Correlation mismatch')
            row={'event_id':scores['event_id'],'method':method,'spearman':correlation}
            for curve in metric['curves']:
                order=sorted(range(len(values)),key=lambda i:(-values[i],scores['events'][i]))[:curve['count']]
                selection=curve['selections'][0]
                if selection['deleted']!=[scores['events'][i] for i in order]: raise RuntimeError('Ranking mismatch')
                change=abs(lookup[()]-lookup[tuple(sorted(selection['deleted']))])
                if abs(change-curve['mean_absolute_change'])>1e-12: raise RuntimeError('Curve arithmetic mismatch')
                row[f"remove_{int(100*curve['fraction'])}pct"]=change; chosen_sets+=1
            flat.append(row)
    with (out/'per_query.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    rng=np.random.default_rng(SEED);summary=[]
    for method in methods:
        rows=[r for r in flat if r['method']==method];values=np.array([r['spearman'] for r in rows if r['spearman'] is not None])
        sample=rng.integers(0,len(values),(5000,len(values)))
        summary.append({'method':method,'mean_spearman':float(values.mean()),'bootstrap95':np.quantile(values[sample].mean(axis=1),[.025,.975]).tolist(),
                        'undefined_queries':len(rows)-len(values),**{key:float(np.mean([r[key] for r in rows])) for key in ['remove_10pct','remove_25pct','remove_50pct']}})
    comparisons={}
    for control in ['gradient','mean_abs_gradient','mean_gradient']:
        differences=[]
        for event_id in sorted(ids):
            values={r['method']:r['spearman'] for r in flat if r['event_id']==event_id}
            if values[control] is not None and values['agop_diagonal'] is not None: differences.append(values['agop_diagonal']-values[control])
        differences=np.array(differences);sample=rng.integers(0,len(differences),(5000,len(differences)))
        comparisons[control]={'mean_spearman_gain':float(differences.mean()),'paired_bootstrap95':np.quantile(differences[sample].mean(axis=1),[.025,.975]).tolist(),'queries':len(differences)}
    signal=all(comparisons[c]['mean_spearman_gain']>0 and comparisons[c]['paired_bootstrap95'][0]>0 for c in ['gradient','mean_abs_gradient'])
    budget={'queries':len(ids),'mean_candidates':float(np.mean([len(c['events']) for c in scored['cases']])),
            'gated_forward_calls':sum(c['gated_forwards'] for c in scored['cases']),'backward_calls':sum(c['backwards'] for c in scored['cases']),
            'native_evaluation_calls':evaluated['native_calls'],'native_audit_calls':audit['native_forward_calls'],
            'scoring_seconds':scored['seconds'],'evaluation_seconds':evaluated['seconds'],
            'point_gradient_seconds':sum(c['point_seconds'] for c in scored['cases']),
            'shared_16_gradient_seconds':sum(c['shared_context_seconds'] for c in scored['cases'])}
    analysis={'summary':summary,'comparisons':comparisons,'next_stage_signal':signal,'budget':budget,'audit':audit,
              'target_inventory_files':len(inventory['files']),'excluded_ids':len(inventory['excluded_ids']),
              'all_one_max_error':max(c['all_one_error'] for c in scored['cases']),
              'directional_checks_passed':sum(d['passed'] for c in scored['cases'] for d in c['finite_difference_checks']),
              'refined_directions':sum(bool(d['refinements']) for c in scored['cases'] for d in c['finite_difference_checks']),
              'ranked_selections_verified':chosen_sets}
    write_json(out/'analysis.json',analysis)
    lines=['# Fresh-query check: does squaring add value?', '',f"**Predefined next-stage signal: {'met' if signal else 'not met'}.** Twenty new fixed queries, same Wikipedia/TGAT checkpoint and direct gate/evaluator settings. All target IDs are disjoint from development and the schema-recovered exclusion inventory.",'',
           'The primary AGOP candidate was selected from the earlier development result. Its new-target scores and comparisons were fixed before new outputs were measured. The original gradient uses one backward pass; each contextual method uses the same 16 gradients.','',
           '| Method | Mean Spearman [95% interval] | Remove 10% | Remove 25% | Remove 50% |','|---|---:|---:|---:|---:|']
    for row in summary:
        lines.append(f"| {row['method']} | {row['mean_spearman']:.4f} [{row['bootstrap95'][0]:.4f}, {row['bootstrap95'][1]:.4f}] | {row['remove_10pct']:.4f} | {row['remove_25pct']:.4f} | {row['remove_50pct']:.4f} |")
    lines+=['','Spearman measures event-order agreement with absolute native singleton-removal effects, not prediction accuracy. Joint-removal curves are secondary and can reflect cancellation.','', '## Paired AGOP differences','']
    for control,row in comparisons.items():
        lo,hi=row['paired_bootstrap95'];lines.append(f"- Versus {control}: {row['mean_spearman_gain']:.5f}, query-bootstrap 95% interval [{lo:.5f}, {hi:.5f}].")
    lines+=['','AGOP diagonal is mean(g_i^2); the matched magnitude control is mean(|g_i|); mean_gradient is |mean(g_i)|. All use the same points in [0.9,1.1], and no variance/rank/seed was tuned. The signal requires improvement over both the one-gradient and mean-absolute-gradient controls.','',
            '## Provenance, checks and cost','',f"Inventoried {len(inventory['files'])} plan/selection/target/manifest files, conservatively excluded {len(inventory['excluded_ids'])} recovered IDs, and selected targets structurally before scoring. Inventory is schema-based: absence from every historical artifact is not guaranteed. No overlap with the 20 AGOP development queries.",
            f"All-one maximum native error {analysis['all_one_max_error']:.3g}; {analysis['directional_checks_passed']}/40 directional checks passed, {analysis['refined_directions']} needing the predefined smaller-step checks. Verified {chosen_sets} ranked native selections. Replayed all {audit['native_forward_calls']} histories with maximum difference {audit['max_logit_error']:.3g}.",
            f"{budget['gated_forward_calls']} gated forwards, {budget['backward_calls']} backwards, plus 20 native scoring baselines; {budget['native_evaluation_calls']} native evaluation forwards and the same count for replay. Scoring/evaluation took {budget['scoring_seconds']:.2f}/{budget['evaluation_seconds']:.2f}s. Original-gradient time {budget['point_gradient_seconds']:.2f}s; shared 16-gradient estimation {budget['shared_16_gradient_seconds']:.2f}s.",
            'Do not interpret a difference from the original 0.83 development mean as method improvement: these are different queries. This is a narrowly frozen new-query check, not a multi-model benchmark, official temporal-explainer comparison, causal explanation, or verified novelty. No follow-up sweep or additional targets were run.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'summary':summary,'comparisons':comparisons,'next_stage_signal':signal,'budget':budget}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);main(parser.parse_args().output)
