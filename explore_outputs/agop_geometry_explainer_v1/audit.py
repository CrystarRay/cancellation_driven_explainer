import itertools
import json
import numpy as np
import pandas as pd
from core import (HERE,PARENT,SEED,GEOMETRY_METHODS,write,sha,verify,
                  bases_from_gradients,native_select,kl_from_logits)


def main():
    source=verify('SOURCE_LOCK.json');fit_source=verify('FIT_SOURCE_LOCK.json');selection=verify('SELECTION_LOCK.json')
    groups=json.loads((HERE/'CASES.json').read_text())['groups'];cases=[c for g in groups for c in g['cases']]
    excluded=set(json.loads((HERE/'CASES.json').read_text())['excluded_sources'])
    assert len({c['source'] for c in cases})==60
    assert not {c['source'] for c in cases}&excluded
    pairs={(c['source'],c['destination']) for c in cases}
    projection_error=0.;score_error=0.;identity_error=0.;blocks=0;selection_count=0;exhaustive=0
    original_selection=[]
    for case in cases:
        saved=np.load(HERE/'fits'/f"{case['id']}.npz")
        geometry=np.load(HERE/'geometry'/f"{case['id']}.npz")
        meta=json.loads((HERE/'geometry'/f"{case['id']}.json").read_text())
        chosen=json.loads((HERE/'selections'/f"{case['id']}.json").read_text())
        native=json.loads((HERE/'native'/f"{case['id']}.json").read_text())
        event_ids=saved['events'];g=saved['target_gradient'];zref=float(saved['original_logit']);offset=float(saved['base_logit'])-zref
        for node in meta['nodes']:
            blocks+=1;number=node['node'];gs=geometry[f'gradients_{number}']
            assert gs.shape==(64,172)
            assert len(set(zip(node['sources'],node['destinations'])))==64
            assert not set(zip(node['sources'],node['destinations']))&pairs
            bases,_,_=bases_from_gradients(gs,SEED+case['event']*10000+number)
            pos=int(np.where(saved['rows']==number)[0][0]);mu=gs.mean(axis=0)
            a=gs.T@gs/64;cov=(gs-mu).T@(gs-mu)/64
            identity_error=max(identity_error,float(np.max(np.abs(a-cov-np.outer(mu,mu)))))
            for method,basis in bases.items():
                rebuilt=basis@basis.T@g[pos]
                projection_error=max(projection_error,float(np.max(np.abs(rebuilt-saved[f'gradient_{method}'][pos]))))
                assert abs(float(saved[f'gradient_{method}'][pos]@(g[pos]-saved[f'gradient_{method}'][pos])))<1e-9
        assert projection_error<1e-9 and identity_error<1e-10
        for method in GEOMETRY_METHODS:
            # Independent reshape/matmul reconstruction of event responses.
            values=saved['direct']+saved['deltas'].reshape(len(event_ids),-1)@saved[f'gradient_{method}'].ravel()
            assert np.max(np.abs(values-saved[f'response_{method}']))<1e-8
            for budget,data in chosen['methods'][method].items():
                kept=data['events'];selection_count+=1
                assert len(kept)==int(budget) and len(set(kept))==len(kept) and set(kept)<=set(event_ids)
                error=offset+values[~np.isin(event_ids,kept)].sum()
                score_error=max(score_error,abs(float(error**2)-data['score'])/max(1.,data['score']))
                assert abs(zref+error-data['predicted_logit'])<1e-8
                if len(event_ids)<=18:
                    ids=np.array(list(itertools.combinations(range(len(event_ids)),int(budget))))
                    best=float(np.min((offset+values.sum()-values[ids].sum(axis=1))**2))
                    assert abs(best-data['score'])<1e-7*max(1.,best), (case['id'],method,budget)
                    exhaustive+=1
        previous=HERE/'native_memory_attempt/native'/f"{case['id']}.json"
        if previous.exists():
            prior=json.loads(previous.read_text());contributions=np.array([prior['contributions'][str(e)] for e in event_ids])
            for budget,data in chosen['methods']['memexplainer_native'].items():
                original_kept,original_score=native_select(event_ids,contributions,prior['logit'],int(budget))
                original_selection.append({'case':case['id'],'budget':int(budget),
                    'same_events':original_kept==data['events'],'original_events':original_kept,
                    'bounded_events':data['events'],'objective_difference':data['score']-original_score})
    assert score_error<1e-8
    raw=pd.read_csv(HERE/'full_table.csv',dtype={'case':str})
    assert len(raw)==6600
    expected=len(cases)*11*5*2
    assert len(raw)==expected
    assert raw.groupby(['case','method','budget','protocol']).size().eq(1).all()
    reference=raw.original_logit.to_numpy();selected=raw.selected_logit.to_numpy()
    p0=np.exp(-np.logaddexp(0.,-reference));p=np.exp(-np.logaddexp(0.,-selected))
    probability_error=float(np.max(np.abs(np.abs(p-p0)-raw.probability_difference)))
    kl=p0*(-np.logaddexp(0.,-reference)+np.logaddexp(0.,-selected))+(1-p0)*(-np.logaddexp(0.,reference)+np.logaddexp(0.,selected))
    kl_error=float(np.max(np.abs(np.maximum(0.,kl)-raw.kl)))
    assert probability_error<1e-12 and kl_error<1e-9
    assert raw.groupby(['case','protocol','selected_events']).selected_logit.nunique().le(1).all()
    fitting=json.loads((HERE/'FIT_AUDIT.json').read_text());native=json.loads((HERE/'NATIVE_AUDIT.json').read_text())
    evaluation=json.loads((HERE/'EVALUATION_AUDIT.json').read_text())
    write(HERE/'NATIVE_SELECTION_PARITY.json',{'checks':original_selection,
        'same_selections':sum(x['same_events'] for x in original_selection),'total':len(original_selection)})
    final={'all60_cases_retained':True,'rows':len(raw),'source_locked_files':len(source['files']),
        'fit_source_locked_files':len(fit_source['files']),'selection_locked_files':len(selection['files']),
        'reconstructed_geometry_blocks':blocks,'projection_max_error':projection_error,
        'agop_covariance_identity_max_error':identity_error,'selection_scores_recomputed':selection_count,
        'surrogate_relative_score_error':score_error,'real_case_exhaustive_objective_checks':exhaustive,
        'probability_metric_recompute_error':probability_error,'kl_metric_recompute_error':kl_error,
        'heldout_target_pairs_excluded_from_all_geometry_probes':True,
        'native_original_attribution_parity_cases':len(native['original40_case_parity']),
        'native_original_selection_identical':sum(x['same_events'] for x in original_selection),
        'native_original_selection_total':len(original_selection),
        'native_selected_histories':evaluation['distinct_native_histories'],
        'finite_difference_passed':fitting['fd_passed'],'finite_difference_total':fitting['fd_total']}
    write(HERE/'FINAL_AUDIT.json',final)
    files={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
           if p.is_file() and p.name!='MANIFEST.json' and '__pycache__' not in p.parts}
    write(HERE/'MANIFEST.json',{'files':files,'includes_failed_attempts_and_completed_logs':True})
    print(json.dumps(final,indent=2))


if __name__=='__main__':main()
