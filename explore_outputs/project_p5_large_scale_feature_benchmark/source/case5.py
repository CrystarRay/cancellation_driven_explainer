"""Decode any saved native explanation into original timestamped event-feature records."""
from pathlib import Path
import json,argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def explain(dataset,query,seed,width,k,method='P4',cohort='test'):
    folder=ROOT/f'runs/{cohort}/{dataset}_{query}_{seed}_{width}'
    rows=pd.read_csv(folder/'metrics.csv');row=rows[(rows.k==k)&(rows.method==method)].iloc[0];tag=row.tag
    s=json.loads((folder/'selections.json').read_text())[tag]
    with np.load(folder/'credits.npz') as a:credit=a[tag]
    meta=pd.read_csv(ROOT/f'census/{dataset}_{query}.csv.gz',dtype={'paths':str}).set_index('event')
    cfg=json.loads((ROOT/'CHECKPOINT_MANIFEST.json').read_text());model=cfg['wikipedia'][str(seed)] if dataset=='wiki' else cfg['reddit']
    rec=next(r for r in json.loads((ROOT/'QUERY_COHORTS.json').read_text()) if r['dataset']==dataset and r['query']==query)
    if method in ['author','author_guided','perm','perm_guided']:meaning='Hierarchical Owen marginal credit relative to fitting mean.'
    elif method=='kernel':meaning='Flat KernelSHAP allocation relative to fitting mean.'
    elif method=='ablation':meaning='Exact observed-background singleton removal relative to fitting mean.'
    elif method=='ig':meaning='16-node path integral times the factual-minus-reference difference.'
    elif method=='midpoint':meaning='Midpoint historical derivative times the factual-minus-reference difference.'
    elif len(credit):meaning='Factual full historical derivative times the factual-minus-fitting-mean difference.'
    else:meaning='The selection procedure does not allocate individual signed credits.'
    with np.load(folder/'native.npz') as a:
        idx=int(row['index']);bits=np.flatnonzero(a['masks'][idx]);assert set(bits)==set(s) and len(s)==k
        features=[]
        for i in s:
            col=int(a['cols'][i]);e=int(a['events'][col//172]);v=meta.loc[e]
            features.append(dict(event_id=e,feature_index=col%172,timestamp=float(v.timestamp),route=v.route,
                min_memory_depth=int(v.min_recurrent) if dataset=='wiki' else None,min_attention_hop=int(v.min_hop) if dataset=='reddit' else None,
                factual_value=float(a['x'][col]),fit_mean=float(a['refs'][0,col]),signed_attribution=float(credit[i]) if len(credit) else None))
        return dict(dataset=dataset,seed=seed,query_id=query,source=rec['source'],destination=rec['destination'],timestamp=rec['time'],method=method,
            feature_budget=k,eligible_width=width,original_logit=float(a['y']),checkpoint_sha256=model['sha256'],selection_provenance=str(folder.relative_to(ROOT)/'trace.json')+'#'+tag,
            attribution_definition=meaning,selected_features=features,panel_reference_ids=a['reference_ids'][:3].tolist(),
            unseen_reference_ids=a['reference_ids'][25:].tolist(),fit_mean_definition='Mean of the 160 earlier rows recorded in QUERY_COHORTS.json',
            keep_logits=a['keep'][idx].tolist(),remove_logits=a['remove'][idx].tolist(),metrics=row.to_dict())
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('dataset');a.add_argument('query',type=int);a.add_argument('seed',type=int);a.add_argument('width',type=int);a.add_argument('k',type=int);a.add_argument('--method',default='P4');a.add_argument('--cohort',default='test')
    print(json.dumps(explain(**vars(a.parse_args())),indent=2))
