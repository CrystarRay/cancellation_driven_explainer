"""H0 plots of recorded paths, scores, chronological forward interventions and timings."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analysis_h0 import ROOT,OUT,CATS,MS
F=ROOT/'figures'
LABEL=dict(zip(MS,['Observed gradient','Midpoint','Integrated Gradients','Singleton ablation','Temporal Owen','KernelSHAP','AGOP secant']))
COL=dict(zip(MS,['#145d57','#bc6532','#76449a','#252b36','#467aa4','#c18c25','#b54571']))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':155})
def end(fig,s,ax=None):
    if ax is not None:
        fig.legend(*ax.get_legend_handles_labels(),loc='lower center',frameon=False,ncol=4)
        fig.tight_layout(rect=(0,.16,1,.97))
    else:fig.tight_layout()
    fig.savefig(F/(s+'.png'),bbox_inches='tight');plt.close(fig)
def lines(ax,d,metric,methods=MS):
    for m in methods:
        v=d[d.method==m].set_index('category').loc[CATS]
        ax.plot(range(5),v[metric],'-o',ms=4,lw=1.6,color=COL[m],label=LABEL[m])
    ax.set_xticks(range(5),CATS);ax.grid(axis='y',alpha=.13)
def main():
    raw=pd.read_csv(OUT/'test_accuracy.csv');f=pd.read_csv(OUT/'test_sparse.csv')
    meta=pd.read_csv(ROOT/'cohort.csv').query("split=='test'");q=int(meta['query'].min())
    trace=pd.read_csv(ROOT/'traces/path_witnesses.csv').query("query==@q and witness=='longest'")
    fig,ax=plt.subplots(figsize=(10.2,4.2));counts=meta[meta['query']==q].set_index('category')
    emax=0
    for i,c in enumerate(CATS):
        r=trace[trace.category==c].iloc[0];z=json.loads(r.gru_commits);sink=json.loads(r.readout_sink);emax=max(emax,len(z))
        y=len(CATS)-i;ax.text(-.2,y,f'{c} · e{int(r.event)}',ha='right',va='center')
        ax.plot(range(len(z)+2),[y]*(len(z)+2),color='#a0a6ae',zorder=1)
        ax.scatter(0,y,marker='s',s=56,c='#9c4261',zorder=2)
        for j,a in enumerate(z):
            ax.scatter(j+1,y,c='#26796b',zorder=2,s=45)
            ax.text(j+1,y+.15,f"b{a['batch']}\nn{a['node']}",fontsize=7,ha='center')
        ax.scatter(len(z)+1,y,marker='D',c='#426d9d',s=44,zorder=2)
        ax.text(len(z)+1.15,y,sink['branch'],va='center',fontsize=8)
    ax.set(xlim=(-2.6,emax+2.5),ylim=(.65,5.65),title=f'Query {q} · one measured longest path per selected donor');ax.axis('off')
    end(fig,'01_dependency_examples')
    avg=raw.groupby(['method','category']).mean(numeric_only=True).reset_index()
    fig,axs=plt.subplots(1,3,figsize=(11,4.4))
    for ax,k,title in zip(axs,['mae','relative_mae','overlap'],['Mean absolute error (logits)','Error / singleton effect scale','Top-16 magnitude overlap']):
        lines(ax,avg,k);ax.set_title(title,fontsize=10)
        if k=='mae':ax.set_yscale('symlog',linthresh=1e-7)
    end(fig,'02_accuracy_depth',axs[0])
    fig,axs=plt.subplots(2,3,figsize=(9,6.2))
    for ax,m in zip(axs.ravel(),[m for m in MS if m!='ablation']):
        for cat in ['short','long']:
            xs=[];ys=[]
            for p in sorted((ROOT/'runs/test').glob(f'seed*/*/{cat}')):
                with np.load(p/'scores.npz') as a,np.load(p/'effects.npz') as g:xs.extend(g['singleton']);ys.extend(a[m])
            ax.scatter(xs,ys,s=4,alpha=.32,c='#006b60' if cat=='long' else '#e6a063',label=cat+' recurrent')
        lim=max(abs(np.array([*ax.get_xlim(),*ax.get_ylim()])))
        ax.plot([-lim,lim],[-lim,lim],c='#555',ls='--',lw=1);ax.set(xscale='symlog',yscale='symlog');ax.set_xscale('symlog',linthresh=1e-5);ax.set_yscale('symlog',linthresh=1e-5)
        ax.set_title(LABEL[m]);ax.tick_params(labelsize=7)
    axs[0,0].legend(frameon=False,fontsize=7);fig.supxlabel('Measured signed singleton change (logits)');fig.supylabel('Predicted signed credit (logits)')
    end(fig,'03_signed_effects')
    fig,axs=plt.subplots(2,2,figsize=(9,6))
    for j,k in enumerate([4,32]):
        g=f[f.k==k].groupby(['method','category'])[['comp','suff']].mean().reset_index()
        for ax,metric in zip(axs[:,j],['comp','suff']):
            lines(ax,g,metric);ax.set_yscale('log');ax.set_title(f'k={k} · '+('removal effect ↑' if metric=='comp' else 'retention error ↓'))
    end(fig,'04_faithfulness',axs[0,0])
    cost=pd.read_csv(OUT/'test_depth_cost.csv')
    fig,axs=plt.subplots(1,2,figsize=(8.8,4.4));lines(axs[0],cost,'seconds');axs[0].set_yscale('log');axs[0].set_ylabel('Median warm attribution time (seconds)')
    lines(axs[1],cost,'forward_rows');axs[1].set_yscale('log');axs[1].set_ylabel('Median native forward rows, including gradients')
    end(fig,'05_cost',axs[0])
    doses=pd.read_csv(OUT/'test_doses.csv')
    fig,axs=plt.subplots(1,2,figsize=(8.7,4));cols=['#008979','#336db1','#8958a6','#af4b45','#b18415']
    for c,color in zip(CATS,cols):
        d=doses[doses.category==c].groupby('dose').mean(numeric_only=True)
        axs[0].plot(d.index,d.normalized_mae,'o-',color=color,label=c)
    axs[0].set(xscale='log',xlabel='Fraction of singleton replacement dose',ylabel='Observed-gradient relative error',title='Same coordinates across four doses')
    gp=pd.read_csv(OUT/'test_games.csv')
    for i,c in enumerate(CATS):
        gg=gp[gp.category==c];ratio=abs(gg.joint_minus_additive)/gg.singleton_l1.clip(lower=1e-12)
        axs[1].scatter(np.full(len(ratio),i),ratio,s=13,alpha=.5,c=cols[i])
        axs[1].scatter(i,np.median(ratio),marker='_',s=200,c='black')
    axs[1].set(yscale='symlog',ylabel='|Joint effect − sum of singletons| / singleton L1',title='Observed nonadditivity by game');axs[1].set_xticks(range(5),CATS)
    end(fig,'06_nonlinearity',axs[0])
    x=raw.query("category=='long' and method=='gradinput'").sort_values(['relative_mae','query','seed'])
    cases=[x.iloc[0],x.iloc[-1]]
    fig,axs=plt.subplots(1,2,figsize=(9.4,4.3))
    for ax,r in zip(axs,cases):
        p=ROOT/f'runs/test/seed{int(r.seed)}/{int(r.query)}/long'
        with np.load(p/'effects.npz') as g,np.load(p/'scores.npz') as a:
            ids=np.argsort(-abs(g['singleton']),kind='stable')[:6];ix=np.arange(len(ids));ax.bar(ix-.27,g['singleton'][ids],width=.26,color='#292e3a',label='Native singleton')
            ax.bar(ix,a['gradinput'][ids],width=.26,color=COL['gradinput'],label='Observed gradient');ax.bar(ix+.27,a['ig'][ids],width=.26,color=COL['ig'],label='IG')
        ax.set_xticks(ix,ids);ax.set(xlabel='Raw coordinate',ylabel='Signed logits',title=f'q{int(r.query)}, e{int(r.event)}, seed {int(r.seed)}\nrelative error {r.relative_mae:.2g}')
    end(fig,'07_long_cases',axs[0])
if __name__=='__main__':main()
