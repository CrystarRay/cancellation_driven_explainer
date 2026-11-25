"""Decode one verified selection using only stored numeric outputs."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parents[1]
def meaning(method):
    if method.startswith('wrap_') or method in ['P2','P4','ordinary','mask','signed_balance']:return 'Factual historical logit gradient times factual minus fitting mean. The wrapper uses a separately stored attribution prior.'
    if method=='P6':return 'Gradient at the all-eligible-features-replaced fitting-mean history times factual minus fitting mean.'
    if method.startswith('panel_'):return 'Uniform mean over the fitting mean and two empirical donor games. '+meaning(method[6:])
    if method.startswith('author'):return 'Pinned author nested event/feature Monte Carlo Owen credit under the specified reference.'
    if method.startswith('perm'):return 'Average signed marginal increment over sampled hierarchical event-block orders; reported selection credit is the fitting-mean path estimate.'
    if method=='kernel':return 'Approximate flat feature Shapley credit from sampled KernelSHAP regression.'
    if method=='ablation':return 'Factual logit minus logit after native replacement of this one original coordinate.'
    if method in ('ig','ig64','IG3_exchange'):return 'Signed integrated partial derivative on the straight reference-to-factual path times factual minus reference.'
    if method in ('gradient','midpoint'):return ('Factual' if method=='gradient' else 'Midpoint')+' logit gradient times factual minus reference.'
    return 'Ordering or greedy edit without an additive attribution.'
def explain(phase,dataset,query,seed,width,k,method):
    tag=f'{method}.{k}';root=D/f'runs/{phase}/{dataset}_{query}_{seed}_{width}'
    for file in root.glob('*/metrics.csv'):
        df=pd.read_csv(file);df=df[df.get('tag',pd.Series(dtype=str))==tag] if 'tag' in df else df.iloc[:0]
        if len(df):break
    else:raise KeyError(f'No completed {tag} for this context')
    folder=file.parent;row=df.iloc[0];sel=json.loads((folder/'selections.json').read_text())[tag]
    with np.load(folder/'scores.npz') as a:score=a[tag]
    trace=json.loads((folder/'traces.json').read_text())[tag]
    if isinstance(trace,dict) and 'origin' in trace:
        archived=D.parent/'project_p6_retained_state_search'/f'runs/test/{root.name}/trace.json'
        trace=json.loads(archived.read_text())[tag]
    with np.load(folder/'native.npz') as u:
        ids=[0,1,2,*range(25,33)];ix=int(row['index']);keep=u['keep'][ix];remove=u['remove'][ix];y=float(u['y']);s=1 if y>=0 else -1
        feature=[]
        for i in sel:
            c=int(u['cols'][i]);feature.append(dict(event_id=int(u['events'][c//172]),feature_index=c%172,factual_value=float(u['x'][c]),reference_values=u['refs'][ids,c].tolist(),signed_attribution=float(score[i]) if score.size else None))
        return dict(dataset=dataset,query=query,checkpoint_seed=seed,candidate_width=width,k=k,method=method,credit_definition=meaning(method),selection_provenance=str(folder.relative_to(D)),reference_ids=u['ids'][ids].tolist(),reference_specification='Fitting mean (-1), two empirical fitting donors, then eight evaluation donors',selected_features=feature,factual_logit=y,keep=keep.tolist(),remove=remove.tolist(),retention_error=abs(keep-y).tolist(),suppression=(s*(y-remove)).tolist(),absolute_removal=abs(y-remove).tolist(),selection_worlds=int(row.worlds),differentiated_worlds=int(row.grad_rows),backward_calls=int(row.back),verification_worlds=int(row.verify_worlds),selection_seconds=float(row.selection_s),verification_seconds=float(row.verify_s),search_trace=trace)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['phase','dataset','query','seed','width','k','method']:parser.add_argument(name,type=int if name in ['query','seed','width','k'] else str)
    print(json.dumps(explain(**vars(parser.parse_args())),indent=2))
