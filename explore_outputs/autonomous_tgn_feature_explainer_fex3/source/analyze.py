"""Analyze sealed FEX3 tables; all comparisons are paired on query identity."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'tables'
OUT.mkdir(exist_ok=True)
FUNCTION=['comp','suff','matched','signed','drop_norm']
ORDER=['v1','midpoint','ig16','owen4','ablation','gradinput','gradient','agop','cov','pca','distance']
NAMES=dict(zip(ORDER,['Event-corrected midpoint','Midpoint','Integrated Gradients','Owen · four paths','Feature ablation','Gradient × difference','Full gradient magnitude','AGOP projection','Gradient covariance','PCA projection','Reference distance']))
def collect(name):
    frames=[]
    for path in sorted((ROOT/'runs').glob(f'*/*/*/*/L*/{name}.csv')):
        split,seed,query,phase,level=path.relative_to(ROOT/'runs').parts[:-1]
        frames.append(pd.read_csv(path).assign(split=split,seed=int(seed[4:]),query=int(query),level=int(level[1:]),phase=phase))
    return pd.concat(frames,ignore_index=True)
def intervals(df,keys,fields):
    rng=np.random.default_rng(640221);out=[]
    for key,d in df.groupby(keys):
        g=d.groupby('query')[fields].mean()
        idx=rng.integers(len(g),size=(5000,len(g)))
        for m in fields:
            v=g[m].to_numpy();lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
            out.append(dict(zip(keys,key),metric=m,n=len(v),difference=v.mean(),low=lo,high=hi,median=np.median(v),targets_positive=int((v>0).sum())))
    return pd.DataFrame(out)
def plot(df,metrics,sg):
    plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False})
    colors={'v1':'#006657','midpoint':'#69a386','ig16':'#5b5594','owen4':'#ad542b','ablation':'#8c477a','agop':'#73859e'}
    fig,axs=plt.subplots(2,2,figsize=(10.4,7.1),layout='constrained')
    for i,level in enumerate([1,2]):
        for j,(metric,title) in enumerate([('comp','Removal effect ↑'),('suff','Retention error ↓')]):
            ax=axs[i,j]
            for method,color in colors.items():
                d=df[(df.level==level)&(df.split=='test')&(df.method==method)].groupby('k')[metric].mean()
                ax.plot(np.arange(4),d.values,color=color,marker='o',markersize=4,lw=2.2 if method=='v1' else 1.3,label=NAMES[method])
            ax.set_xticks(range(4),[4,8,16,32]);ax.set_xlabel('Selected event–coordinate pairs');ax.set_ylabel('Absolute logit change')
            ax.set_title(f'{level} historical event'+('s' if level>1 else '')+' · '+title)
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(ROOT/'figures/heldout_fidelity.png',dpi=175);plt.close(fig)
    names=['v1','midpoint','ig16','owen4','ablation','gradinput']
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    v=metrics[(metrics.split=='test')&(metrics.level==2)].set_index('method')
    for ax,metric,title in [(axs[0],'online_ms','Attribution latency'),(axs[1],'event_sum_mae','Mean absolute event-total discrepancy')]:
        ax.barh(np.arange(len(names)),v.loc[names,metric],color=[colors.get(n,'#aaa') for n in names])
        ax.set_yticks(range(len(names)),[NAMES[n] for n in names]);ax.invert_yaxis();ax.set_title(title)
        if metric=='online_ms':ax.set_xscale('log');ax.set_xlabel('Milliseconds per query · log scale')
        else:ax.set_xlabel('Logit units')
    fig.savefig(ROOT/'figures/quality_cost.png',dpi=175);plt.close(fig)
def main():
    f=collect('fidelity');assert len(f)==(12+8)*3*2*4*len(ORDER)
    cost=collect('cost');events=collect('event_totals');stable=collect('stability')
    qkeys=['split','seed','query','level']
    c=cost[cost.state=='original'].copy()
    ref=c[c.method=='gradient'].set_index(qkeys)
    cols=['seconds','forward_rows','reverse_calls','reverse_rows']
    c=c.set_index(qkeys)
    for method in ['gradinput','agop','cov','pca']:
        match=c.method==method
        c.loc[match,cols]=c.loc[match,cols].to_numpy()+ref.loc[c[match].index,cols].to_numpy()
    c=c.reset_index();c['online_ms']=c.seconds*1000
    ev=events.copy();ev['event_sum_mae']=abs(ev.event_owen_total-ev.attribution_total)
    ev.loc[ev.method.isin(['gradient','distance']),'event_sum_mae']=np.nan
    pooled=f.groupby(['split','level','method'])[FUNCTION].mean().join(c.groupby(['split','level','method'])[['online_ms','forward_rows','reverse_calls','reverse_rows']].mean()).join(ev.groupby(['split','level','method']).event_sum_mae.mean()).reset_index()
    pooled.to_csv(OUT/'overall.csv',index=False)
    for col in ['seed','k']:
        f.groupby(['split','level','method',col])[FUNCTION].mean().reset_index().to_csv(OUT/f'by_{col}.csv',index=False)
    good=stable[stable.eligible]
    good.groupby(['split','level','method'])[['jaccard','cosine']].mean().reset_index().merge(stable.groupby(['split','level','method']).eligible.mean().reset_index(),on=['split','level','method']).to_csv(OUT/'stability.csv',index=False)
    good.groupby(['split','level','query','method'])[['jaccard','cosine']].mean().reset_index().to_csv(OUT/'stability_by_query.csv',index=False)
    keys=qkeys+['k'];v=f[f.method=='v1'].set_index(keys)
    dif=[]
    for method,d in f.groupby('method'):
        d=d.set_index(keys).sort_index()
        diff=v[FUNCTION]-d[FUNCTION];diff['suff']*=-1
        dif.append(diff.assign(comparator=method).reset_index())
    dif=pd.concat(dif);ci=intervals(dif,['split','level','comparator'],['comp','suff','matched']);ci.to_csv(OUT/'paired_intervals.csv',index=False)
    dif.groupby(['split','level','query','comparator'])[['comp','suff','matched']].mean().to_csv(OUT/'paired_query.csv')
    sub=[]
    for path in (ROOT/'subgames').glob('*/*/metrics.csv'):
        sub.append(pd.read_csv(path).assign(split=path.parents[1].name))
    sg=pd.concat(sub);sg.groupby(['split','method'])[['mae','max_error','spearman']].mean().to_csv(OUT/'subgame.csv')
    base=sg[sg.method=='v1'].set_index(['split','query','seed'])
    comp=[]
    for m,d in sg.groupby('method'):
        c0=d.set_index(['split','query','seed'])
        comp.append((c0[['mae']]-base[['mae']]).assign(comparator=m).reset_index())
    intervals(pd.concat(comp),['split','comparator'],['mae']).to_csv(OUT/'subgame_intervals.csv',index=False)
    error=[]
    for path in (ROOT/'runs').glob('*/*/*/base/L*/scores.npz'):
        split,seed,q,_,level=path.relative_to(ROOT/'runs').parts[:-1]
        a=np.load(path);z=a['original_owen_half_difference'];s=a['original_owen4']
        error.append(dict(split=split,seed=seed,query=q,level=level,owen_half_disagreement=np.linalg.norm(z)/max(1e-15,np.linalg.norm(s))))
    pd.DataFrame(error).to_csv(OUT/'owen_sampling.csv',index=False)
    plot(f,pooled,sg)
    print(pooled[(pooled.split=='test')&(pooled.level==2)].round(5).to_string(index=False))
    print(ci[(ci.split=='test')&(ci.level==2)&ci.comparator.isin(['midpoint','ig16','owen4','ablation'])].round(5).to_string(index=False))
if __name__=='__main__':main()
