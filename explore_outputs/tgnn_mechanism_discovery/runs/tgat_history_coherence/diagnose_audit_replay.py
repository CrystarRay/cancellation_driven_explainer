"""Diagnose independent rotation replay; leaves locked sources and outcomes intact."""
from pathlib import Path
import importlib.util
import json
import numpy as np
p=Path(__file__).with_name('audit.py');spec=importlib.util.spec_from_file_location('frozen_audit',p);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
from sampling_cliff.history_prediction import _load
for ds in ('wikipedia','reddit'):
    fs=a.load(a.RESULTS/f'{ds}_history_coherence_features.json')['cases'];ys=a.load(a.RESULTS/f'{ds}_history_coherence_outcomes.json')['cases'];_,_,frozen=_load(ds)
    for i,(case,y) in enumerate(zip(fs,ys)):
        if case['rotation_event'] is None:continue
        probe,old,changes,paths=a.extract(frozen,case);e=case['rotation_event'];f=case['events'][str(e)];side=int(f['focal_name'].split('/')[0]);other=1-side
        matrix=np.stack([changes[e][g][r].double().numpy() for g,r,_ in paths[e] if g//2==other]);summed=matrix.sum(0);direction=summed/np.linalg.norm(summed)
        target=np.array(f['endpoint_sums'][side]);target/=np.linalg.norm(target)
        for arm,sign in [('high',1),('low',-1)]:
            v=direction-sign*target;den=v@v;moved=matrix@(np.eye(len(v))-2*np.outer(v,v)/den) if den>1e-24 else matrix.copy()
            saved=y['rotation']['contexts'][arm]['errors'];err=float(np.max(abs(moved.sum(0)-saved['rotated_endpoint_sum'])))
            if err>1e-10:
                print(json.dumps({'dataset':ds,'index':i,'event':e,'arm':arm,'endpoint_sum_replay_max_error':err,'original_sum_max_error':float(np.max(abs(summed-saved['original_endpoint_sum']))),'gram_max_error':float(np.max(abs(matrix@matrix.T-moved@moved.T))),'matrix_norm':float(np.linalg.norm(matrix)),'householder_denominator':float(den),'saved_errors':{k:v for k,v in saved.items() if 'sum' not in k}}),flush=True)
                break
        else:continue
        break
