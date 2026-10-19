"""Independent pair arithmetic, metric and fresh native inference audit."""
from __future__ import annotations
from datetime import datetime,timezone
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


def sigmoid(x):return float(1/(1+np.exp(-np.clip(x,-35,35))))


def chosen(pred,f0,task):
    rows=sorted(pred.items(),key=lambda item:tuple(map(int,item[0].split(','))))
    sign=1 if f0>=0 else -1
    if task=='factual':return min(rows,key=lambda item:abs(f0-item[1]))[0]
    return max(rows,key=lambda item:sign*(f0-item[1]))[0]


def main():
    lock=json.loads(e.LOCK.read_text());manifest=json.loads((RUN/'selections_manifest.json').read_text())
    assert manifest['lock_sha256']==e.sha256_file(e.LOCK)
    analysis=json.loads((RUN/'analysis.json').read_text())
    counts={'queries':0,'pairs':0,'fresh_pair_replays':0,'selection_checks':0}
    result_hashes={};max_error=0.
    for ds in e.DATASETS:
        plan=e.read_plan(ds)
        selected_path=RUN/f'{ds}_selections.json';outcome_path=RUN/f'{ds}_outcomes.json'
        assert e.sha256_file(selected_path)==manifest['selections'][ds]
        selected=json.loads(selected_path.read_text());outcome=json.loads(outcome_path.read_text())
        result_hashes[ds]={'selections':e.sha256_file(selected_path),'outcomes':e.sha256_file(outcome_path)}
        assert outcome['manifest_sha256']==e.sha256_file(RUN/'selections_manifest.json')
        count=len(plan['cases'])
        assert count>=57 and count+len(plan['ineligible_target_ids'])==60
        assert len(selected['cases'])==len(outcome['cases'])==count
        contributions={'pair_mae':[],'factual':[],'counterfactual':[]}
        _,_,frozen=e._load(ds)
        for index,(case,features,labels) in enumerate(zip(plan['cases'],selected['cases'],outcome['cases'])):
            assert case['target']['event_id']==features['target_event_id']==labels['target_event_id']
            ids=case['candidates'];f0=features['baseline_logit'];singles=features['singleton_logits']
            assert len(ids)==6 and ids==sorted(set(ids)) and len(labels['native_pair_logits'])==15
            native_base=e.native_logit(frozen,case,())
            assert abs(native_base-f0)<1e-6
            for event in ids[:2] if index<2 else ():
                assert abs(e.native_logit(frozen,case,(event,))-singles[str(event)])<1e-5
            errors={'additive':[],'csi':[]}
            for pair in itertools.combinations(ids,2):
                key=','.join(map(str,pair));i,j=map(str,pair)
                additive=singles[i]+singles[j]-f0
                tau=features['interaction_tau'][key]
                corrected=additive+tau
                assert abs(additive-features['additive_predictions'][key])<1e-10
                assert abs(corrected-features['csi_predictions'][key])<1e-10
                for name,value in (('additive',additive),('csi',corrected)):
                    errors[name].append(abs(value-labels['native_pair_logits'][key]))
                if index<2:
                    replay=e.native_logit(frozen,case,pair)
                    err=abs(replay-labels['native_pair_logits'][key]);assert err<1e-5
                    max_error=max(max_error,err);counts['fresh_pair_replays']+=1
                counts['pairs']+=1
            assert max(abs(features['singleton_surrogate'][str(k)]-singles[str(k)]) for k in ids)<1e-5
            for method,pred in (('additive',features['additive_predictions']),('csi',features['csi_predictions'])):
                for task in ('factual','counterfactual'):
                    assert ','.join(map(str,features['selected'][method][task]))==chosen(pred,f0,task)
                    counts['selection_checks']+=1
            f_add=','.join(map(str,features['selected']['additive']['factual']))
            f_csi=','.join(map(str,features['selected']['csi']['factual']))
            c_add=','.join(map(str,features['selected']['additive']['counterfactual']))
            c_csi=','.join(map(str,features['selected']['csi']['counterfactual']))
            actual=labels['native_pair_logits'];sign=1 if f0>=0 else -1;p0=sigmoid(f0)
            contributions['pair_mae'].append(float(np.mean(errors['additive'])-np.mean(errors['csi'])))
            contributions['factual'].append(abs(p0-sigmoid(actual[f_add]))-abs(p0-sigmoid(actual[f_csi])))
            contributions['counterfactual'].append(sign*(sigmoid(actual[c_add])-sigmoid(actual[c_csi])))
            counts['queries']+=1
        for j,(name,v) in enumerate(contributions.items()):
            stored=analysis['datasets'][ds]['comparisons'][name]
            assert np.max(abs(np.array(v)-stored['values']))<1e-10
            assert abs(np.mean(v)-stored['mean'])<1e-10
            seed=20261017+(0 if ds=='wikipedia' else 100)+j
            rng=np.random.default_rng(seed);draw=rng.integers(0,count,size=(10000,count))
            bounds=np.quantile(np.asarray(v)[draw].mean(1),[.025,.975])
            assert np.max(abs(bounds-stored['bootstrap_95']))<1e-10
            assert stored['pass']==bool(stored['mean']>0 and bounds[0]>0)
        print(f'Audited {ds}: {count} queries, {15*count} pair outcomes, 30 fresh pair replays',flush=True)
    for name in ('pair_mae','factual','counterfactual'):
        assert analysis['gates'][name]==all(analysis['datasets'][ds]['comparisons'][name]['pass'] for ds in e.DATASETS)
    assert analysis['bounded_pilot_better']==bool(analysis['gates']['pair_mae'] and
                                                 (analysis['gates']['factual'] or analysis['gates']['counterfactual']))
    result={'status':'PASS','finished_at':datetime.now(timezone.utc).isoformat(),'counts':counts,
            'max_fresh_error':max_error,'analysis_sha256':e.sha256_file(RUN/'analysis.json'),
            'lock_sha256':e.sha256_file(e.LOCK),'manifest_sha256':e.sha256_file(RUN/'selections_manifest.json'),
            'output_hashes':result_hashes}
    e.save(RUN/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
