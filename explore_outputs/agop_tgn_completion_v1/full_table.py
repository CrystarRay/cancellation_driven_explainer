"""Independent arithmetic checks and complete four-setting table from locked runs."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from correction import HERE, VALIDATION
import campaign as c
import importlib.util
_spec=importlib.util.spec_from_file_location('locked_validation_analysis',VALIDATION/'analyze.py')
_validation_analysis=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_validation_analysis)
bootstrap=_validation_analysis.bootstrap

LABELS={'gradient':'Single gradient','mean_gradient':'Absolute mean gradient',
        'mean_abs_gradient':'Mean absolute gradient','agop_diagonal':'AGOP diagonal',
        'agop_rank2':'AGOP rank-2','integrated_gradients':'Integrated Gradients (64)',
        'attention_sum':'Attention sum','recent':'Recent events','random':'Random (32 average)'}
PATHS={
    'wikipedia_tgat':VALIDATION/'runs_resolution_v1/wikipedia_tgat',
    'reddit_tgat':VALIDATION/'runs/reddit_tgat',
    'wikipedia_tgn':HERE/'runs_v2/wikipedia_tgn',
    'reddit_tgn':HERE/'runs_v2/reddit_tgn',
}


def collect(setting,out):
    plan=c.locked(out); q=json.loads((out/'qualification.json').read_text())
    if not q['passed']: raise RuntimeError(f'{setting} not numerically qualified')
    score=json.loads((out/'scores.json').read_text()); evaluation=json.loads((out/'evaluation.json').read_text())
    audit=json.loads((out/'audit.json').read_text())
    if score['plan_sha256']!=c.sha256_file(out/'plan.json') or score['qualification_sha256']!=c.sha256_file(out/'qualification.json'):
        raise RuntimeError('Score provenance mismatch')
    if evaluation['scores_sha256']!=c.sha256_file(out/'scores.json') or audit['evaluation_sha256']!=c.sha256_file(out/'evaluation.json'):
        raise RuntimeError('Evaluation/audit provenance mismatch')
    if not audit['passed'] or audit['native_forward_calls']!=evaluation['native_calls']: raise RuntimeError('Replay incomplete')
    if len(score['cases'])!=20 or len(evaluation['cases'])!=20: raise RuntimeError('Query coverage')
    per_method={name:{'spearman':[],'repetitions':[],'curves':{str(f):[] for f in (.1,.25,.5)}} for name in LABELS}
    scipy_checks=0; cancellation=[]
    for case,s,e in zip(plan['cases'],score['cases'],evaluation['cases'],strict=True):
        if case['target']['event_id']!=s['event_id'] or s['event_id']!=e['event_id'] or case['events']!=e['events']:
            raise RuntimeError('Shared-query/candidate mismatch')
        effects=abs(np.asarray(e['single_signed_effects'])); cache={tuple(v['deleted']):v['logit'] for v in e['native_sets']}
        for eid,observed in zip(e['events'],e['single_signed_effects'],strict=True):
            if abs(e['full_logit']-cache[(eid,)]-observed)>1e-12: raise RuntimeError('Singleton arithmetic mismatch')
        gs=np.asarray(s['context_gradients']); ma=abs(gs).mean(1); am=abs(gs.mean(1)); squared=(gs*gs).mean(1)
        for name,expected in [('mean_abs_gradient',ma),('mean_gradient',am),('agop_diagonal',squared)]:
            np.testing.assert_allclose(s['scores'][name],expected,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(squared,ma*ma+abs(gs).var(1),atol=1e-10,rtol=1e-10)
        cancellation.append({'event_id':s['event_id'],
            'sign_flip_event_fraction_by_seed':((gs>0).any(1)&(gs<0).any(1)).mean(1).tolist(),
            'magnitude_weighted_cancellation_by_seed':np.divide((ma-am).sum(1),ma.sum(1),out=np.zeros(3),where=ma.sum(1)>0).tolist()})
        for metric in e['metrics']:
            name=metric['method']; reps=s['scores'][name]
            refs=[float(spearmanr(v,effects).statistic) for v in reps]
            if not np.isfinite(refs).all(): raise RuntimeError('Undefined correlation; do not drop query')
            np.testing.assert_allclose(refs,metric['spearman_repetitions'],atol=1e-12,rtol=0)
            if abs(np.mean(refs)-metric['spearman'])>1e-12: raise RuntimeError('Correlation mean mismatch')
            scipy_checks+=len(refs); per_method[name]['spearman'].append(metric['spearman']); per_method[name]['repetitions'].append(refs)
            for curve in metric['curves']:
                changes=[]
                for values,sel in zip(reps,curve['selections'],strict=True):
                    count=max(1,int(np.ceil(curve['fraction']*len(e['events']))))
                    order=sorted(range(len(e['events'])),key=lambda i:(-values[i],e['events'][i]))
                    if sel['deleted']!=[e['events'][i] for i in order[:count]]: raise RuntimeError('Rank/cardinality mismatch')
                    if sel['logit']!=cache[tuple(sorted(sel['deleted']))]: raise RuntimeError('Selection/cache mismatch')
                    effect=abs(e['full_logit']-sel['logit']); changes.append(effect)
                    if abs(effect-sel['absolute_change'])>1e-12: raise RuntimeError('Curve arithmetic mismatch')
                if abs(np.mean(changes)-curve['mean_absolute_change'])>1e-12: raise RuntimeError('Curve mean mismatch')
                per_method[name]['curves'][str(curve['fraction'])].append(curve['mean_absolute_change'])
    methods={name:{'mean_spearman':float(np.mean(v['spearman'])),'per_query_spearman':v['spearman'],
        'seed_means':np.mean(v['repetitions'],axis=0).tolist() if len(v['repetitions'][0])==3 else None,
        'mean_absolute_removal_change':{f:float(np.mean(x)) for f,x in v['curves'].items()}} for name,v in per_method.items()}
    diag=np.array(per_method['agop_diagonal']['spearman'])
    contrasts={name:bootstrap(diag-np.array(per_method[name]['spearman'])) for name in ('gradient','mean_abs_gradient')}
    cancellation_gain=bootstrap(np.array(per_method['mean_abs_gradient']['spearman'])-np.array(per_method['mean_gradient']['spearman']))
    result={'setting':setting,'source':str(out),'plan_sha256':c.sha256_file(out/'plan.json'),
        'evaluation_sha256':c.sha256_file(out/'evaluation.json'),'qualified':True,
        'derivative_correction':setting.endswith('_tgn'),'methods':methods,'paired_agop_minus':contrasts,
        'queries':len(evaluation['cases']),'query_ids':[e['event_id'] for e in evaluation['cases']],
        'qualification_directions':sum(len(v['finite_difference_checks']) for v in q['cases']),
        'qualified_queries':sum(v['passed'] for v in q['cases']),
        'audit':audit,'scipy_correlation_checks':scipy_checks,
        'scoring_backwards':sum(v['backwards'] for v in score['cases']),
        'scoring_gated_forwards':sum(v['gated_forwards'] for v in score['cases']),
        'scoring_seconds':score['seconds'],'evaluation_seconds':evaluation['seconds'],
        'max_ig_completeness_error':max(abs(v['ig_completeness_error']) for v in score['cases']),
        'mean_abs_ig_completeness_error':float(np.mean([abs(v['ig_completeness_error']) for v in score['cases']])),
        'cancellation':{'per_query':cancellation,'mean_sign_flip_event_fraction':float(np.mean([v['sign_flip_event_fraction_by_seed'] for v in cancellation])),
            'mean_magnitude_weighted_fraction':float(np.mean([v['magnitude_weighted_cancellation_by_seed'] for v in cancellation])),
            'paired_mean_abs_minus_abs_mean':cancellation_gain}}
    if setting.endswith('_tgn'):
        forward={}
        for phase in ('qualification','scoring'):
            records=json.loads((out/f'{phase}_forward_audit.json').read_text())['cases']
            if len(records)!=20: raise RuntimeError('Forward identity audit coverage')
            if any(v['max_forward_difference']!=0 for v in records): raise RuntimeError('Corrected forward differs')
            expected=7 if phase=='qualification' else 113
            if any(v['native_checks']!=expected or v['backwards']!=expected for v in records):
                raise RuntimeError('Missing native comparison at gradient point')
            forward[phase]={'native_identity_checks':sum(v['native_checks'] for v in records),
                'max_forward_difference':max(v['max_forward_difference'] for v in records),
                'fully_masked_rows':sum(v['masked_rows'] for v in records),
                'corrected_rows':sum(v['saturated_rows'] for v in records)}
        result['forward_identity_audit']=forward
    return result


def main():
    rows={name:collect(name,out) for name,out in PATHS.items()}
    for dataset in ('wikipedia','reddit'):
        if rows[f'{dataset}_tgat']['query_ids']!=rows[f'{dataset}_tgn']['query_ids']: raise RuntimeError('Cross-model targets differ')
    summary={'settings':rows,'analysis_source_sha256':c.sha256_file(Path(__file__)),
        'bootstrap_source_sha256':c.sha256_file(VALIDATION/'analyze.py'),
        'primary_metric':'equal-query mean within-query Spearman vs absolute native singleton-removal logit effect',
        'tgn_label':'native forward, fixed released memory, corrected fully masked row gradients',
        'all_methods':list(LABELS),'new_tgn_native_replay_calls':sum(rows[k]['audit']['native_forward_calls'] for k in rows if k.endswith('_tgn')),
        'all_four_native_replay_calls':sum(v['audit']['native_forward_calls'] for v in rows.values())}
    c.write_json(HERE/'FULL_TABLE.json',summary)
    with (HERE/'full_table.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['method',*PATHS])
        for name,label in LABELS.items(): writer.writerow([label,*[rows[k]['methods'][name]['mean_spearman'] for k in PATHS]])
    print((HERE/'full_table.csv').read_text())
    for key,row in rows.items():
        print(key,json.dumps({'agop_contrasts':row['paired_agop_minus'],
            'cancellation_gain':row['cancellation']['paired_mean_abs_minus_abs_mean'],
            'IG_max_error':row['max_ig_completeness_error']}))


if __name__=='__main__': main()
