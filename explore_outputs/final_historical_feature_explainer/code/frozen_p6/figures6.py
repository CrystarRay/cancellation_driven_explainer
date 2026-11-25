"""All figures are generated from native measurements in the release."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]
def frame(n):return pd.read_csv(R/'tables'/(n+'.csv'))
def lab(n):return {'wiki':'Wikipedia TGN','reddit':'Reddit TGAT'}.get(n,n)
def save(f,i,title):f.suptitle(title,fontsize=13,weight='bold');f.savefig(R/f'figures/{i:02}.png',dpi=170,bbox_inches='tight');plt.close(f)
def canvas():return plt.subplots(1,2,figsize=(10,4),layout='constrained')
def bars(i,title,df,m,metric,ylabel):
    f,axs=canvas()
    for ax,ds in zip(axs,['wiki','reddit']):
        v=df[df.dataset==ds].groupby('method')[metric].mean().reindex(m).dropna()
        ax.barh(v.index,v,color=['#187665' if n in ['P6','full','current','A_empty_panel','one_start'] else '#6381a4' for n in v.index]);ax.invert_yaxis();ax.set(xlabel=ylabel,title=lab(ds))
    save(f,i,title)
def lines(i,title,df,names,x,y,ylabel):
    f,axs=canvas()
    for ax,ds in zip(axs,['wiki','reddit']):
        for m in names:
            v=df[(df.dataset==ds)&(df.method==m)].groupby(x)[y].mean()
            if len(v):ax.plot(v.index,v,marker='o',label=m)
        ax.set(title=lab(ds),xlabel=x,ylabel=ylabel);ax.legend(fontsize=8)
    save(f,i,title)
def main():
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,'font.size':9.5})
    dev=frame('dev');sel=frame('select');full=frame('all');test=full[full.stage=='test'];proposal=frame('proposals');diag=frame('diagnosis');summ=frame('summary')
    f,ax=plt.subplots(figsize=(9,4),layout='constrained');v=full.groupby('stage').size().reindex(['dev','select','combine','refine','prune','test'])
    ax.bar(v.index,v.values,color='#187665');ax.set(ylabel='Native selections with verified outcomes',xlabel='Protocol stage');save(f,1,'Executed research stages')
    lines(2,'Native error of the best initial candidate',dev,['P4','P2','A_signed','A_empty_panel'],'d','initial','Mean initial absolute logit error')
    lines(3,'Held-out exchange error at a retained feature set',diag,['residual','current','secant','ridge'],'d','mae','Exchange logit MAE')
    lines(4,'Initialization strategies after bounded search',dev,['A_magnitude','A_construct','A_signed','A_empty_mean','A_empty_panel'],'d','panel','Panel retention error')
    zz=proposal[(proposal.stage=='test')&proposal.method.isin(['P6','P2','P4','ordinary'])].groupby(['dataset','method','query','k','d','seed','round'],as_index=False).incumbent.min()
    lines(5,'Native search trajectory on new links',zz,['P6','P2','P4','ordinary'],'round','incumbent','Mean best verified error')
    f,axs=canvas()
    for ax,ds in zip(axs,['wiki','reddit']):
        pots=sorted((R/'tables').glob('proposals_'+ds+'_*_1152_8.npz'))
        entries=[]
        for path in pots:
            with np.load(path) as a:
                test_ix=~a['fit'];entries.append(np.stack([a['actual'][test_ix],a['factual'][test_ix],a['current'][test_ix]]))
        native,factual,current=np.concatenate(entries,axis=1).reshape(3,-1)
        ax.scatter(native,factual-native,alpha=.45,s=9,label='Factual');ax.scatter(native,current-native,alpha=.45,s=9,label='Current');ax.axhline(0,color='k',lw=.7);ax.set(title=lab(ds),xlabel='Native swap response',ylabel='Forecast minus native response');ax.legend()
    save(f,6,'Proposal calibration at 1,152 candidates · k=8')
    bars(7,'When to spend another backward pass',dev,['A_signed','B_current','C_always','C_drift','C_cost','C_disagree'],'panel','Native mean panel error')
    lines(8,'Trust restriction and coordinated swaps',dev,['A_signed','D_trust','D_double','D_random'],'d','panel','Native mean panel error')
    lines(9,'Single start versus a portfolio and beam',dev,['A_signed','E_portfolio','E_beam'],'d','panel','Native mean panel error')
    budget=frame('budget')
    lines(10,'Fidelity under registered selection-world ceilings',budget,['ordinary','panel','adaptive'],'cap','panel','Native mean panel error')
    f,axs=canvas()
    for ax,ds in zip(axs,['wiki','reddit']):
        v=test[test.dataset==ds].groupby('method')[['end_s','panel']].mean()
        for m in ['P6','P2','P4','IG3_exchange','gradient','ordinary','ig','random','always_release']:
            ax.scatter(v.loc[m,'end_s'],v.loc[m,'panel']);ax.annotate(m,v.loc[m,['end_s','panel']],fontsize=7,xytext=(2,3),textcoords='offset points')
        ax.set(title=lab(ds),xlabel='Preparation-inclusive seconds',ylabel='Mean panel error')
    save(f,11,'Observed fidelity and preparation-inclusive latency')
    f,axs=canvas()
    for ax,ds in zip(axs,['wiki','reddit']):
        test[(test.dataset==ds)&test.method.isin(['P6','P2','P4','ordinary','IG3_exchange'])].groupby('method')[['panel','unseen','tail']].mean().plot.bar(ax=ax);ax.tick_params(axis='x',rotation=25);ax.set(title=lab(ds),xlabel='',ylabel='Absolute logit error')
    save(f,12,'Three panel references and eight value-disjoint donors')
    for i,d in [(13,576),(14,1152)]:lines(i,f'Independent retention at {d} historical coordinates',test[test.d==d],['P6','P2','P4','ordinary','IG3_exchange'],'k','panel','Native mean panel error')
    bars(15,'Tournament on four separate links per dataset',sel,['A_empty_panel','B_current','C_always','D_double','E_beam','F_stop','ordinary','P2'],'panel','Mean panel error')
    comb=frame('combine');ref=frame('refine')
    bars(16,'Adding double exchanges and reallocating the second start',pd.concat([sel[sel.method=='D_double'],comb,ref[ref.method=='one_start']]),['D_double','A_empty_panel','plus_D_double','one_start'],'panel','Mean panel error')
    prune=frame('prune');bars(17,'Backward elimination · full policy also the final policy',prune,['full','single_slope','single_moves','less_depth','magnitude','factual_origin','no_feedback'],'panel','Native pruning-cohort error')
    sota=frame('sota');bars(18,'Expensive comparators · one fresh link per dataset',sota,['P6','P2','P4','ordinary','ig','ablation','perm_guided'],'panel','Mean panel error')
    for i,label in [(19,'gain'),(20,'loss')]:
        f,axs=canvas()
        for ax,ds in zip(axs,['wiki','reddit']):
            v=json.loads((R/f'examples/{ds}_{label}.json').read_text());feat=v['selected_features'];ax.barh([f"{r['event_id']} / {r['feature_index']}" for r in feat],[r['signed_attribution'] for r in feat]);ax.axvline(0,color='k',lw=.75)
            ax.set(title=f"{lab(ds)} · link {v['query_id']}",xlabel='Signed local credit',ylabel='Historical event / raw coordinate')
        save(f,i,'Illustrative '+label+' relative to P2 · 1,152 candidates, k=8')
if __name__=='__main__':main()
