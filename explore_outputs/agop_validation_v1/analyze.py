"""Fixed query-bootstrap contrasts and independent artifact arithmetic audit."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr as scipy_spearmanr

import campaign as c


def bootstrap(values):
    values=np.asarray(values,dtype=float)
    sample=np.random.default_rng(20261027).integers(0,len(values),(10000,len(values)))
    draws=values[sample].mean(1)
    return {'mean':float(values.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist(),
            'ci_family8':np.quantile(draws,[.003125,.996875]).tolist(),
            'wins':int(sum(values>1e-12)),'ties':int(sum(abs(values)<=1e-12)),
            'losses':int(sum(values < -1e-12))}


def summary():
    rows=[]
    for dataset,backbone in itertools.product(('wikipedia','reddit'),('tgat','tgn')):
        name=f'{dataset}_{backbone}'; original=c.HERE/'runs'/name; c.locked(original)
        q=json.loads((original/'qualification.json').read_text())
        if any(v['all_one_error']>1e-6 or v['preserved_support_error']>1e-6 or not v['occurrence_mapping_passed'] for v in q['cases']):
            raise RuntimeError('Native identity or occurrence mapping failed')
        extended=c.HERE/'runs_resolution_v1'/name
        out=original if q['passed'] else extended
        if not q['passed'] and not (out/'qualification.json').exists(): raise RuntimeError('Resolution incomplete')
        c.locked(out); final=json.loads((out/'qualification.json').read_text())
        row={'setting':name,'original_queries_passed':sum(v['passed'] for v in q['cases']),
            'original_directions_passed':sum(d['passed'] for v in q['cases'] for d in v['finite_difference_checks']),
            'original_directions_total':sum(len(v['finite_difference_checks']) for v in q['cases']),
            'final_queries_passed':sum(v['passed'] for v in final['cases']),
            'qualified':final['passed'],'resolution_extension':out!=original,'directory':str(out),
            'query_ids':[v['event_id'] for v in q['cases']],
            'failed_query_ids':[v['event_id'] for v in final['cases'] if not v['passed']]}
        if not final['passed']:
            row['status']='native_numerical_qualification_failed'; rows.append(row); continue
        audit=json.loads((out/'audit.json').read_text()); evaluation=json.loads((out/'evaluation.json').read_text())
        scores=json.loads((out/'scores.json').read_text())
        if not audit['passed'] or audit['evaluation_sha256']!=c.sha256_file(out/'evaluation.json'):
            raise RuntimeError('Missing or stale replay audit')
        if scores['qualification_sha256']!=c.sha256_file(out/'qualification.json'): raise RuntimeError('Qualification changed')
        names=list(scores['cases'][0]['scores']); method_metrics={}; arithmetic_checks=0
        for name in names:
            per_query=[]; repetition_rows=[]; curves={str(f):[] for f in (.1,.25,.5)}; stability=[]; undefined=0
            for e,s in zip(evaluation['cases'],scores['cases'],strict=True):
                if e['event_id']!=s['event_id'] or e['events']!=s['events']: raise RuntimeError('Query alignment mismatch')
                metric=next(v for v in e['metrics'] if v['method']==name)
                values=s['scores'][name]; effects=abs(np.asarray(e['single_signed_effects']))
                for seed_index,gs in enumerate(np.asarray(s['context_gradients'])):
                    formulas={'mean_gradient':abs(gs.mean(0)), 'mean_abs_gradient':abs(gs).mean(0),
                              'agop_diagonal':np.sum(gs*gs,axis=0)/16}
                    for method,expected in formulas.items():
                        np.testing.assert_allclose(s['scores'][method][seed_index],expected,rtol=1e-12,atol=1e-12)
                corrs=[c.spearman(v,effects) for v in values]; valid=[v for v in corrs if v is not None]
                for v,stored in zip(values,corrs,strict=True):
                    reference=float(scipy_spearmanr(v,effects).statistic)
                    if stored is None:
                        if np.isfinite(reference): raise RuntimeError('Undefined correlation mismatch')
                    elif not np.isfinite(reference) or abs(reference-stored)>1e-12:
                        raise RuntimeError('Independent SciPy Spearman mismatch')
                undefined+=len(corrs)-len(valid)
                if not valid: raise RuntimeError('Primary undefined; do not silently drop query')
                corr=float(np.mean(valid))
                if abs(corr-metric['spearman'])>1e-12: raise RuntimeError('Mean correlation arithmetic failed')
                per_query.append(corr); repetition_rows.append(corrs); arithmetic_checks+=1
                cache={tuple(v['deleted']):v['logit'] for v in e['native_sets']}
                for event,effect in zip(e['events'],e['single_signed_effects'],strict=True):
                    if abs(e['full_logit']-cache[(event,)]-effect)>1e-12: raise RuntimeError('Singleton arithmetic failed')
                for curve in metric['curves']:
                    changes=[]
                    for sel in curve['selections']:
                        key=tuple(sorted(sel['deleted']))
                        if sel['logit']!=cache[key]: raise RuntimeError('Curve/cache mismatch')
                        change=abs(e['full_logit']-sel['logit']); changes.append(change)
                        if abs(change-sel['absolute_change'])>1e-12: raise RuntimeError('Curve effect mismatch')
                    if abs(np.mean(changes)-curve['mean_absolute_change'])>1e-12: raise RuntimeError('Curve mean mismatch')
                    curves[str(curve['fraction'])].append(float(np.mean(changes))); arithmetic_checks+=len(changes)+1
                if name in ('mean_gradient','mean_abs_gradient','agop_diagonal','agop_rank2'):
                    stability.extend(c.spearman(values[i],values[j]) for i,j in itertools.combinations(range(3),2))
            reps=np.asarray(repetition_rows,dtype=float)
            method_metrics[name]={'mean_spearman':float(np.mean(per_query)),'per_query':per_query,
                'seed_mean_spearman':reps.mean(0).tolist() if reps.shape[1]==3 else None,
                'mean_seed_rank_stability':float(np.mean(stability)) if stability else None,
                'curves':{f:float(np.mean(v)) for f,v in curves.items()},'undefined_correlations':undefined}
        diag=np.array(method_metrics['agop_diagonal']['per_query'])
        contrasts={name:bootstrap(diag-np.array(method_metrics[name]['per_query']))
                   for name in ('gradient','mean_abs_gradient','mean_gradient','agop_rank2')}
        timings={k:float(np.mean([s['timings'][k] for s in scores['cases']])) for k in scores['cases'][0]['timings']}
        row.update(status='qualified_after_resolution_extension' if out!=original else 'qualified_original_protocol',
            queries=len(evaluation['cases']),mean_candidate_count=float(np.mean([len(v['events']) for v in evaluation['cases']])),
            methods=method_metrics,paired_diagonal_minus=contrasts,audit=audit,
            native_evaluation_calls=evaluation['native_calls'],scoring_seconds=scores['seconds'],
            evaluation_seconds=evaluation['seconds'],mean_component_seconds=timings,
            scoring_backwards=sum(v['backwards'] for v in scores['cases']),
            scoring_gated_forwards=sum(v['gated_forwards'] for v in scores['cases']),
            qualification_backwards_original=sum(v['backwards'] for v in q['cases']),
            max_ig_completeness_error=float(max(abs(v['ig_completeness_error']) for v in scores['cases'])),
            mean_abs_ig_completeness_error=float(np.mean([abs(v['ig_completeness_error']) for v in scores['cases']])),
            arithmetic_checks=arithmetic_checks)
        rows.append(row)
    result={'settings':rows,'primary_family_size':8,'bootstrap_repetitions':10000,'bootstrap_seed':20261027,
            'metric':'equal-query mean within-query Spearman vs absolute native single-removal logit effect',
            'analysis_source_sha256':c.sha256_file(Path(__file__))}
    c.write_json(c.HERE/'SUMMARY.json',result)
    print(json.dumps([{k:r[k] for k in ('setting','status','original_queries_passed','final_queries_passed')} for r in rows]))
    for r in rows:
        if r['qualified']:
            print(r['setting'],json.dumps(r['paired_diagonal_minus']))


if __name__=='__main__': summary()
