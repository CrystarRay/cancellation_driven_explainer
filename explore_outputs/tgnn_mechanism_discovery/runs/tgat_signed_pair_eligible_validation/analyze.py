"""Predeclared paired-query explainability metrics and bootstrap gates."""
from __future__ import annotations
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

RUN=Path(__file__).resolve().parent
PILOT=RUN.parent/'tgat_signed_pair_explainer'
spec=importlib.util.spec_from_file_location('candidate',PILOT/'experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
e.RUN=RUN;e.LOCK=RUN/'lock.json'


def sigmoid(x):
    return float(1/(1+np.exp(-np.clip(x,-35,35))))


def ci(values,seed):
    v=np.asarray(values,dtype=float);rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(v),size=(10000,len(v)))
    means=v[draws].mean(1)
    return {'mean':float(v.mean()),'bootstrap_95':[float(x) for x in np.quantile(means,[.025,.975])],
            'values':v.tolist()}


def evaluate_dataset(ds):
    plan=e.read_plan(ds)
    sealed=json.loads((RUN/'selections_manifest.json').read_text())
    for name,digest in sealed['selections'].items():
        assert e.sha256_file(RUN/f'{name}_selections.json')==digest
    selections=json.loads((RUN/f'{ds}_selections.json').read_text())
    outcomes=json.loads((RUN/f'{ds}_outcomes.json').read_text())
    assert outcomes['manifest_sha256']==e.sha256_file(RUN/'selections_manifest.json')
    rows=[]
    for selected,actual in zip(selections['cases'],outcomes['cases']):
        assert selected['target_event_id']==actual['target_event_id']
        f0=selected['baseline_logit'];p0=sigmoid(f0);sign=1 if f0>=0 else -1
        pairs=actual['native_pair_logits'];error={m:{} for m in ('additive','csi')}
        for k,native in pairs.items():
            error['additive'][k]=abs(selected['additive_predictions'][k]-native)
            error['csi'][k]=abs(selected['csi_predictions'][k]-native)
        metrics={}
        for method in ('additive','csi','recency'):
            factual=','.join(map(str,selected['selected'][method]['factual']))
            cf=','.join(map(str,selected['selected'][method]['counterfactual']))
            assert factual in pairs and cf in pairs
            nf,nc=pairs[factual],pairs[cf]
            metrics[method]={'factual_probability_error':abs(p0-sigmoid(nf)),
                             'factual_logit_error':abs(f0-nf),
                             'counterfactual_probability_gain':sign*(p0-sigmoid(nc)),
                             'counterfactual_logit_gain':sign*(f0-nc),
                             'counterfactual_flip':bool((f0>=0)!=(nc>=0))}
        oracle_f=min(pairs,key=lambda k:(abs(p0-sigmoid(pairs[k])),tuple(map(int,k.split(',')))))
        oracle_c=min(pairs,key=lambda k:(-sign*(p0-sigmoid(pairs[k])),tuple(map(int,k.split(',')))))
        metrics['oracle']={'factual_probability_error':abs(p0-sigmoid(pairs[oracle_f])),
                           'counterfactual_probability_gain':sign*(p0-sigmoid(pairs[oracle_c])),
                           'counterfactual_flip':bool((f0>=0)!=(pairs[oracle_c]>=0))}
        effects=[f0-v for v in selected['singleton_logits'].values()]
        hidden=sum(1 for i,j in itertools.combinations(range(6),2)
                   if effects[i]*effects[j]<0 and abs(effects[i]+effects[j])<.5*(abs(effects[i])+abs(effects[j])))
        rows.append({'target_event_id':selected['target_event_id'],
                     'pair_mae':{m:float(np.mean(list(v.values()))) for m,v in error.items()},
                     'metrics':metrics,'opposed_canceling_singleton_pairs':hidden,
                     'explain_seconds':selected['total_explain_seconds'],
                     'feature_and_selection_seconds':selected['feature_and_selection_seconds'],
                     'pair_evaluation_seconds':actual['native_pair_evaluation_seconds']})
    assert len(rows)==len(plan['cases']) and len(rows)>=57
    contrasts={
      'pair_mae': [r['pair_mae']['additive']-r['pair_mae']['csi'] for r in rows],
      'factual': [r['metrics']['additive']['factual_probability_error']-r['metrics']['csi']['factual_probability_error'] for r in rows],
      'counterfactual':[r['metrics']['csi']['counterfactual_probability_gain']-r['metrics']['additive']['counterfactual_probability_gain'] for r in rows]}
    comparisons={name:ci(values,20261017+(0 if ds=='wikipedia' else 100)+j) for j,(name,values) in enumerate(contrasts.items())}
    for value in comparisons.values():value['pass']=bool(value['mean']>0 and value['bootstrap_95'][0]>0)
    summaries={}
    for method in ('additive','csi','recency','oracle'):
        summaries[method]={}
        for metric in ('factual_probability_error','counterfactual_probability_gain','counterfactual_flip'):
            summaries[method][metric]=float(np.mean([r['metrics'][method][metric] for r in rows]))
    return {'rows':rows,'comparisons':comparisons,'methods':summaries,
            'opposed_canceling_pair_rate':float(np.mean([r['opposed_canceling_singleton_pairs']/15 for r in rows])),
            'median_explain_seconds':float(np.median([r['explain_seconds'] for r in rows])),
            'median_native_pair_oracle_seconds':float(np.median([r['pair_evaluation_seconds'] for r in rows])),
            'query_count':len(rows)}


def main():
    datasets={ds:evaluate_dataset(ds) for ds in e.DATASETS}
    gates={name:all(d['comparisons'][name]['pass'] for d in datasets.values())
           for name in ('pair_mae','factual','counterfactual')}
    result={'datasets':datasets,'gates':gates,
            'bounded_pilot_better':bool(gates['pair_mae'] and (gates['factual'] or gates['counterfactual']))}
    e.save(RUN/'analysis.json',result)
    print(json.dumps({'gates':gates,'bounded_pilot_better':result['bounded_pilot_better'],
                      'means':{ds:{m:r['comparisons'][m]['mean'] for m in gates} for ds,r in datasets.items()}},indent=2))


if __name__=='__main__':main()
