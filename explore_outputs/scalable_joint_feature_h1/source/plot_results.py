"""Measured effects, uncertainty and service cost figures for H1."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from workload import ROOT

T=ROOT/'tables';F=ROOT/'figures'
METHODS={'singletons':'Singleton sum','ig':'IG16','owen':'Temporal Owen','kernelshap':'KernelSHAP',
         'agop':'AGOP secant','midpoint':'Midpoint','observed':'Observed gradient'}
plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':10})
def save(fig,name):
    fig.tight_layout();fig.savefig(F/(name+'.png'),dpi=160,bbox_inches='tight');plt.close(fig)
def main():
    df=pd.read_csv(T/'test_summary.csv').query("metric=='relative_mae'").set_index('method').loc[list(METHODS)]*1
    fig,ax=plt.subplots(figsize=(7.8,3.9));y=np.arange(len(df))
    ax.errorbar(df['mean']*100,y,xerr=np.array([df['mean']-df.lower,df.upper-df['mean']])*100,fmt='o',capsize=3,color='#157566')
    ax.set_yticks(y,list(METHODS.values()));ax.invert_yaxis();ax.set_xlabel('Normalized signed-effect MAE (%) · 95% query-cluster intervals')
    ax.set_title('3,273 unqueried group requests across four targets');save(fig,'signed_accuracy')
    g=pd.read_csv(T/'test_groups.csv').query('novel');x=pd.read_csv(T/'test_cross_components.csv').query('novel')
    fig,axs=plt.subplots(1,2,figsize=(9,3.8))
    dims=['proximal','deep','cross'];cols=['#136f62','#8d5382','#a76721']
    for col,p in zip(cols,dims):
        z=g[g.panel==p];axs[0].scatter(z.exact,z.singletons-z.exact,s=9,alpha=.33,color=col,label=p)
        v=x[x.panel==p];axs[1].scatter(v.within,v.between,s=9,alpha=.33,color=col)
    for ax in axs:
        ax.set_xscale('symlog',linthresh=1e-7);ax.set_yscale('symlog',linthresh=1e-7);ax.axhline(0,color='.5',lw=.6)
    axs[0].set(xlabel='Exact joint loss (logits)',ylabel='Singleton sum − joint loss',title='Error of the additive approximation')
    axs[1].set(xlabel='Sum of within-event interaction terms',ylabel='Between-event interaction (logits)',title='Groups spanning two events')
    axs[0].legend(frameon=False,fontsize=8);save(fig,'interaction_components')
    raw=pd.read_csv(T/'test_cost.csv');cached=pd.read_csv(T/'test_cached_cost.csv');single=pd.read_csv(T/'test_singleton_serving.csv')
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.9));a=raw.groupby('method').seconds.sum().sort_values()
    axs[0].barh([METHODS.get(k,k.replace('_',' ')) for k in a.index],a.values,color='#407389')
    axs[0].set(xlabel='Aggregate worker-seconds',title='Warm scoring of 3,672 requests')
    import json
    offline=sum(json.loads(f.read_text())['build_seconds'] for f in (ROOT/'contexts').glob('seed*/prepare.json'))
    bottom=np.zeros(2);labels=['Exact physical edits','Shared singletons']
    for values,c,l in [([offline]*2,'#a5acb8','Build all three state caches'),([cached.setup_s.sum(),single.setup_s.sum()],'#528a8a','Open target and donor graphs'),([cached.total_after_loading_requests_s.sum()-cached.setup_s.sum(),single.total_s.sum()-single.setup_s.sum()],'#d99945','Compute and return effects')]:
        axs[1].bar(labels,values,bottom=bottom,color=c,label=l);bottom+=values
    axs[1].set(ylabel='Accounted worker-seconds',title='Replay and setup included');axs[1].legend(frameon=False,fontsize=7)
    save(fig,'cost_and_reuse')
    broad=pd.read_csv(T/'broad_pair_interactions.csv')
    fig,ax=plt.subplots(figsize=(6.6,3.7))
    for query,part in g.groupby('query'):
        rates=part.groupby('size').material_interaction.mean()
        ax.plot(rates.index,rates.values,'-o',label=f'q{query}')
    ax.set_xticks([2,4,8]);ax.set(xlabel='Number of edited historical coordinates',ylabel='Fraction with material nonadditivity',title='Group interactions differ across queries')
    ax.legend(frameon=False,ncol=2,fontsize=8);save(fig,'group_sizes')
if __name__=='__main__':main()
