"""Look up a sealed explanation for a measured query. Writes the feature table to stdout."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def verify(folder):
    lock=json.loads((folder/'lock.json').read_text())
    for key,file in [('selection_sha256','selections.json'),('score_sha256','scores.npz')]:
        if hashlib.sha256((folder/file).read_bytes()).hexdigest()!=lock[key]:
            raise ValueError(f'Unverified artifact {folder/file}')
    return lock

def explain(query,seed,level,method,k):
    cohort=pd.read_csv(ROOT/'cohort.csv')
    rows=cohort[cohort['query']==query]
    if len(rows)!=1:raise ValueError(f'Query {query} is outside the registered cohort.')
    q=rows.iloc[0]
    parent=ROOT/'runs'/q['split']/f'seed{seed}'/str(query)
    if not parent.exists():raise ValueError('No measured result for this query and checkpoint.')
    methods=[]
    for folder in sorted(parent.glob(f'*/L{level}')):
        if not (folder/'completed.json').is_file():continue
        lock=verify(folder)
        for selection in json.loads((folder/'selections.json').read_text()):
            if selection['state']!='original' or selection['k']!=k:continue
            methods.append(selection['method'])
            if selection['method']!=method:continue
            pos=np.asarray(selection['indices'],dtype=int)
            events=np.asarray(lock['events'])
            assert np.array_equal(np.array(selection['features']),np.column_stack([events[pos//172],pos%172]))
            base=parent/'base'/f'L{level}'
            if folder!=base:verify(base)
            with np.load(folder/'scores.npz') as features, np.load(base/'scores.npz') as baseline:
                frame=pd.DataFrame(dict(selection_position=np.arange(1,k+1),query=query,seed=seed,
                    target_source=int(q.source),target_destination=int(q.destination),query_timestamp=q.time,
                    method=method,event_id=events[pos//172],
                    event_timestamp=np.asarray([q.source_event_time,q.destination_event_time])[pos//172],
                    feature_coordinate=pos%172,observed_value=features['x'][pos],
                    reference_value=features['reference'][pos],signed_method_score=features['original_'+method][pos],
                    signed_single_replacement_logit=baseline['original_ablation'][pos]))
            fidelity=pd.read_csv(folder/'fidelity.csv')
            group=fidelity[(fidelity.method==method)&(fidelity.k==k)].iloc[0]
            summary=dict(original_logit=group.original,removed_selected_logit=group.removed,
                         retained_selected_logit=group.retained,signed_group_logit_effect=group.signed,
                         sufficiency_error=group.suff,counts_by_event={int(e):int((frame.event_id==e).sum()) for e in events})
            return frame,summary
    raise ValueError(f'No completed {method} at level {level} and k={k}. Available: {sorted(set(methods))}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('query',type=int);p.add_argument('--seed',type=int,choices=[11,29,47],default=11)
    p.add_argument('--level',type=int,choices=[1,2],default=2)
    p.add_argument('--method',default='ig16');p.add_argument('--k',type=int,choices=[4,8,16,32],default=8)
    a=p.parse_args();frame,summary=explain(a.query,a.seed,a.level,a.method,a.k)
    print(json.dumps(summary,indent=2),file=sys.stderr);frame.to_csv(sys.stdout,index=False)
