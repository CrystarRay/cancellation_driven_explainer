"""Compute locked per-target comparisons and draw figures from recorded interventions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
F3=ROOT.parent/'autonomous_tgn_feature_explainer_fex3'
TABLE=ROOT/'tables'
NAMES={'agop_secant':'AGOP secant','agop':'AGOP projection','ig16':'IG16','v1':'Isotropic secant','temporal_owen':'TGNNSHAP port','kernelshap':'KernelSHAP','owen4':'4-order Owen','midpoint':'Midpoint','gradinput':'Grad × difference','gradient':'Gradient','ablation':'Ablation','cov':'Gradient covariance','pca':'PCA','distance':'Reference distance'}
METRICS=['comp','suff','matched']
def read_runs(split,name):
    data=[]
    for p in sorted((ROOT/'runs'/split).glob(f'seed*/*/{name}.csv')):
        data.append(pd.read_csv(p).assign(seed=int(p.parent.parent.name[4:]),query=int(p.parent.name)))
    return pd.concat(data,ignore_index=True)
def write(df,name):
    df.to_csv(TABLE/(name+'.csv'),index=False)
def main():
    test=read_runs('test','fidelity')
    assert len(test)==36*14*4 and not test.duplicated(['query','seed','method','k']).any()
    write(test,'heldout_interventions')
    avg=test.groupby('method')[METRICS].mean().reset_index()
    write(avg,'heldout_means')
    for keys,tag in [(['method','k'],'budget'),(['method','seed'],'seed'),(['method','query'],'query')]:
        write(test.groupby(keys)[METRICS].mean().reset_index(),'heldout_by_'+tag)
    prior=[]
    for p in sorted((F3/'runs/dev').glob('seed*/*/*/L2/fidelity.csv')):
        prior.append(pd.read_csv(p).assign(seed=int(p.parents[3].name[4:]),query=int(p.parents[2].name)))
    dev=pd.concat([read_runs('dev','fidelity'),pd.read_csv(ROOT/'agop/development.csv').query("method=='agop_secant'"),*prior],ignore_index=True)
    assert len(dev)==24*14*4
    write(dev.groupby('method')[METRICS].mean().reset_index(),'development_means')
    costs=read_runs('test','cost').query("state=='original'").copy()
    columns=['seconds','forward_rows','reverse_calls','reverse_rows']
    gradient=costs[costs.method=='gradient'].set_index(['query','seed'])[columns]
    # Cached endpoint gradients in the benchmark are chargeable to each independent method.
    for idx,row in costs[costs.method.isin(['agop','cov','pca','gradinput'])].iterrows():
        costs.loc[idx,columns]=row[columns].astype(float).values+gradient.loc[(row['query'],row.seed)].values
    write(costs,'standalone_query_cost')
    cost=costs.groupby('method').agg(median_seconds=('seconds','median'),mean_seconds=('seconds','mean'),forward_rows=('forward_rows','mean'),backward_calls=('reverse_calls','mean'),backward_rows=('reverse_rows','mean')).reset_index()
    write(cost,'cost_summary')
    grouped=test.groupby(['query','method'])[METRICS].mean().unstack('method')
    clusters=np.random.default_rng(81346).integers(0,len(grouped),size=(5000,len(grouped)))
    pairs=[]
    for candidate in ['agop_secant','agop']:
        for other in NAMES:
            for metric,sign in zip(METRICS,[1,-1,1]):
                a=sign*(grouped[metric,candidate]-grouped[metric,other]).to_numpy()
                lo,hi=np.quantile(a[clusters].mean(axis=1),[.025,.975])
                pairs.append(dict(candidate=candidate,baseline=other,metric=metric,mean=a.mean(),ci_low=lo,ci_high=hi,median=np.median(a),wins=int((a>1e-12).sum()),ties=int((abs(a)<=1e-12).sum()),queries=len(a)))
    write(pd.DataFrame(pairs),'paired_target_bootstrap')
    stable=read_runs('test','stability');write(stable,'stability')
    write(stable[stable.eligible].groupby(['state','method']).agg(jaccard=('jaccard','mean'),cosine=('cosine','mean'),max_score_change=('max_score_change','max'),logit_change=('logit_change',lambda z:z.abs().max()),target_seeds=('seed','size')).reset_index().assign(target_seeds=lambda f:f.target_seeds//4),'stability_summary')
    peaks=[]
    for p in (ROOT/'runs/test').glob('seed*/*/evaluated.json'):
        sel=json.loads((p.parent/'lock.json').read_text());measure=json.loads(p.read_text());peaks.append(dict(query=p.parent.name,seed=p.parents[1].name[4:],selection_rss_kib=sel['peak_rss_kib'],**measure))
    write(pd.DataFrame(peaks),'evaluation_cost')
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    methods=['agop_secant','temporal_owen','kernelshap','ig16','midpoint','v1','agop']
    for metric,axis,title in zip(('comp','suff'),ax,('Feature removal','Feature retention')):
        for m in methods:
            s=test[test.method==m].groupby('k')[metric].mean()
            axis.plot(s.index,s,'o-',ms=3,label=NAMES[m])
        axis.set(title=title,xlabel='Selected event–feature coordinates',ylabel='Mean absolute logit '+('change ↑' if metric=='comp' else 'error ↓'),xticks=[4,8,16,32])
        axis.spines[['top','right']].set_visible(False)
    ax[1].legend(fontsize=8);fig.savefig(ROOT/'figures/budget_curves.png',dpi=185);plt.close(fig)
    f=avg.merge(cost,on='method').sort_values('median_seconds')
    fig,ax=plt.subplots(1,2,figsize=(10.6,4.9),layout='constrained')
    for i,metric in enumerate(['comp','suff']):
        for j,r in enumerate(f.itertuples()):
            ax[i].scatter(r.median_seconds,getattr(r,metric),s=30);ax[i].annotate(str(j+1),(r.median_seconds,getattr(r,metric)),xytext=(1,4),textcoords='offset points',fontsize=7)
        ax[i].set(xscale='log',xlabel='Standalone cached-query attribution, median seconds',ylabel='Removal ↑' if i==0 else 'Retention error ↓')
    fig.suptitle('Measured explanation cost on the frozen Wikipedia TGN')
    fig.text(.5,-.1,'    '.join(f'{j+1} {NAMES[m]}' for j,m in enumerate(f.method[:7]))+'\n'+'    '.join(f'{j+8} {NAMES[m]}' for j,m in enumerate(f.method[7:])),ha='center',fontsize=8)
    fig.savefig(ROOT/'figures/quality_cost.png',dpi=185,bbox_inches='tight');plt.close(fig)
    example=test.query('method=="agop_secant" and seed==11 and k==4').sort_values('query').iloc[0]
    q=int(example['query']);folder=ROOT/'runs/test/seed11'/str(q)
    a=np.load(folder/'scores.npz');raw=a['original_agop_secant'];observed=a['x'];ref=a['ref']
    ids=json.loads((folder/'lock.json').read_text())['events']
    ab=a['original_ablation']
    ix=np.lexsort((np.arange(len(raw)),-abs(raw)))[:8]
    write(pd.DataFrame([dict(query=q,seed=11,event=ids[j//172],coordinate=j%172,observed=observed[j],reference=ref[j],signed_score=raw[j],individual_native_removal=ab[j]) for j in ix]),'example_explanation')
if __name__=='__main__':main()
