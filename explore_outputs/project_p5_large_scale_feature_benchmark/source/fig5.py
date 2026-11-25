"""Scientific figures from stored benchmark results."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parents[1]
def df(name):return pd.read_csv(OUT/'tables'/(name+'.csv'))
DS=['wiki','reddit'];W=[72,144,288,576,1152];colors=['#137669','#c6692b','#4b6598','#884b70','#7c853d','#555555']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=colors),'font.size':9.5})
def panels(title,sub=''):
    f,axs=plt.subplots(1,2,figsize=(10.5,4.4),layout='constrained');f.suptitle(title+('\n'+sub if sub else ''),weight='bold')
    for ds,ax in zip(DS,axs):ax.set_title('Wikipedia · TGN' if ds=='wiki' else 'Reddit · TGAT');ax.grid(axis='y',alpha=.18)
    return f,axs
def save(f,name):f.savefig(OUT/'figures'/(name+'.png'),dpi=175,bbox_inches='tight');plt.close(f)
def lines(name,title,data,metric,label,methods,log=False):
    f,axs=panels(title)
    for ds,ax in zip(DS,axs):
        for m in methods:
            z=data[(data.dataset==ds)&(data.method==m)].sort_values('d')
            if len(z):ax.plot(z.d,z[metric],marker='o',label=m)
        ax.set(xscale='log',xticks=W,xticklabels=list(map(str,W)),xlabel='Eligible historical coordinates',ylabel=label)
        if log:ax.set_yscale('log')
        ax.legend(fontsize=8,ncol=2)
    save(f,name)
def main():
    census=df('census').query("split=='test'");sc=df('scaling');allrows=df('all_measurements');main=allrows[allrows.phase=='test'];comp=allrows[allrows.phase=='cost']
    f,axs=panels('Historical dependency census · 24 independent links per dataset')
    for ds,ax in zip(DS,axs):
        z=census[census.dataset==ds].sort_values('query')
        for key,name in [('history','Native history'),('reachable','Reachable events'),('capacity_eligible','Within serving limit')]:ax.plot(range(1,len(z)+1),z[key],label=name)
        ax.set(yscale='log',xlabel='Chronological link',ylabel='Events (log scale)');ax.legend(fontsize=8)
    save(f,'01_census')
    f,axs=panels('Candidate width and event coverage')
    for ds,ax in zip(DS,axs):
        z=df('pool_structure').query('dataset==@ds').groupby('d').mean(numeric_only=True)
        bars=ax.bar(np.arange(5),z.index)
        for b,n,e in zip(bars,W,z.events):ax.text(b.get_x()+b.get_width()/2,b.get_height()+18,f'{int(e)} events',ha='center',fontsize=8)
        ax.set(xticks=np.arange(5),xticklabels=W,xlabel='Registered scale',ylabel='Realized original feature count',ylim=(0,1280))
    save(f,'02_candidate_counts')
    dd=df('census_depth').query("split=='test'");f,axs=panels('Depth of structurally reachable events')
    for ds,ax in zip(DS,axs):
        field='min_recurrent' if ds=='wiki' else 'min_hop';z=dd[(dd.dataset==ds)&(dd.field==field)].groupby(['low','high'],as_index=False)['count'].sum()
        ax.bar(range(len(z)),z['count']);ax.set(xticks=range(len(z)),xticklabels=[str(v.high) if v.high-v.low<=2 else f'{v.low+1}–{v.high}' for v in z.itertuples()],ylabel='Reachable event–query pairs',xlabel='Minimum recurrent updates (0 includes direct-only)' if ds=='wiki' else 'Minimum attention hops');ax.tick_params(axis='x',labelrotation=25)
    save(f,'03_depth')
    f,axs=panels('Functional signal in newly added coordinates')
    sig=df('independent_signal').query("kind=='singleton'")
    for ds,ax in zip(DS,axs):
        z=sig[sig.dataset==ds];threshold=.0001 if ds=='wiki' else .0005
        ax.boxplot([abs(z[z.width==w].effect)+1e-10 for w in W],tick_labels=W,showfliers=False);ax.axhline(threshold,color=colors[1],ls='--',label='Materiality threshold')
        ax.set(yscale='log',ylabel='Absolute native singleton effect + 1e−10',xlabel='Increment ending at width');ax.legend(fontsize=8)
    save(f,'04_signal')
    names=['P4','P2','P3','matched','ig','wrap_ig']
    for number,col,title,y in [('05','panel','Sparse sufficiency','Panel mean absolute logit error'),('06','unseen','Transfer to strictly unseen donors','Mean held-out retention error'),('07','suppression','Predicted-class suppression','Signed suppression (logits)'),('08','end_s','Preparation-inclusive latency','Seconds per explanation')]:
        lines(number+'_'+col,title,sc,col,y,names)
    lines('09_worlds','Selection worlds · acquisition cost included',sc,'worlds','Native selection worlds',['P4','P2','ig','ablation','perm_guided','author_guided'],True)
    # Mean full-cohort curves and measured individual cost-panel methods use different links; show identical links here.
    support=comp[['dataset','query','seed','d','k']].drop_duplicates();cost=pd.concat([main.merge(support),comp])
    f,axs=panels('Fidelity and charged latency · common cost panel at 1,152 cells')
    for ds,ax in zip(DS,axs):
        z=cost[(cost.dataset==ds)&(cost.d==1152)].groupby('method').mean(numeric_only=True)
        methods=['P4','P2','matched','grad_extended','gradient','perm_guided','ablation','wrap_ig']
        for i,m in enumerate(methods):
            r=z.loc[m];ax.scatter(r.end_s,r.panel,s=54,label=m,marker=['o','s','^','D'][i//2])
        ax.set(xscale='log',xlabel='Preparation-inclusive seconds (log scale)',ylabel='Panel retention error');ax.legend(ncol=2,fontsize=8)
    save(f,'10_frontier')
    z=cost.groupby(['dataset','method','d'],as_index=False).mean(numeric_only=True)
    lines('11_owen','Hierarchical attribution in subset search · common cost panel',z,'end_s','Preparation-inclusive seconds',['matched','wrap_author','author_guided','perm_guided','wrap_perm'],True)
    f,axs=panels('P4 minus P2 · paired panel retention error')
    dif=df('paired').query("method=='P2' and metric=='panel'")
    for ds,ax in zip(DS,axs):
        v=dif[(dif.dataset==ds)&dif.regime.isin(list(map(str,W)))].copy();v['d']=v.regime.astype(int);v=v.sort_values('d')
        ax.errorbar(np.arange(5),v['diff'],yerr=[v['diff']-v.lo,v.hi-v['diff']],fmt='o-',capsize=4);ax.axhline(0,c='#666',ls='--');ax.set(xticks=np.arange(5),xticklabels=W,ylabel='Difference, query-bootstrap 95% interval',xlabel='Eligible coordinates')
    save(f,'12_p4_p2')
    f,axs=panels('Same-size pathway comparison · separate development pools, d = 72')
    d=df('diagnostics');d=d[d.phase.isin(['direct','deep','enriched'])]
    for ds,ax in zip(DS,axs):
        v=d[d.dataset==ds].groupby(['phase','method']).panel.mean().unstack().loc[['direct','deep','enriched'],['P4','P2','matched']]
        v.plot.bar(ax=ax,rot=0);ax.set(xlabel='Enrollment policy',ylabel='Mean panel error');ax.legend(fontsize=8)
    save(f,'13_pathway')
    f,axs=panels('Independent signal strata · fraction of sampled ring cells above threshold')
    for ds,ax in zip(DS,axs):
        v=df('signal_strata').query("dataset==@ds and method in ['P4','P2']")
        for (m,g),z0 in v.groupby(['method','signal_group']):ax.plot(z0.d,z0.panel,marker='o',label=m+' · '+g.replace('_',' '))
        ax.set(xscale='log',xticks=W,xticklabels=W,xlabel='Eligible coordinates',ylabel='Mean panel error');ax.legend(fontsize=8)
    save(f,'14_signal_strata')
    f,axs=panels('P4 donor robustness · eight held-out historical values')
    for ds,ax in zip(DS,axs):
        v=sc[(sc.dataset==ds)&(sc.method=='P4')]
        for m in ['panel','worst','unseen','tail']:ax.plot(v.d,v[m],'o-',label=m)
        ax.set(xscale='log',xticks=W,xticklabels=W,xlabel='Eligible coordinates',ylabel='Absolute retention error');ax.legend()
    save(f,'15_robustness')
    f,axs=panels('P4 time by operation · shared costs charged per explanation')
    for ds,ax in zip(DS,axs):
        v=main[(main.dataset==ds)&(main.method=='P4')].groupby('d').mean(numeric_only=True);v['local']=v.select_s-v.reverse_s-v.forward_s;v['prep']=v.end_s-v.warm_s
        v[['prep','reverse_s','forward_s','local','verify_s']].rename(columns={'prep':'Preparation','reverse_s':'Gradient','forward_s':'Search replay','local':'Subset scoring','verify_s':'Verification'}).plot.bar(stacked=True,ax=ax,rot=0)
        ax.set(xlabel='Eligible coordinates',ylabel='Seconds');ax.legend(fontsize=7)
    save(f,'16_costs')
    f,axs=panels('Checkpoint-specific P4 retention')
    for ds,ax in zip(DS,axs):
        v=df('per_seed').query("dataset==@ds and method=='P4'")
        for sd,z0 in v.groupby('seed'):ax.plot(z0.d,z0.panel,'o-',label=f'Final1985 seed {sd}' if ds=='wiki' else 'Frozen TGAT')
        ax.set(xscale='log',xticks=W,xticklabels=W,xlabel='Eligible coordinates',ylabel='Panel error');ax.legend()
    save(f,'17_seeds')
    for label,n,title in [('gain','18','Largest P4 panel improvement versus P2'),('loss','19','Largest P4 panel deterioration versus P2')]:
        f,axs=panels(title+' · 1,152 candidates, k = 8')
        for ds,ax in zip(DS,axs):
            r=json.loads((OUT/f'examples/{ds}_{label}.json').read_text());v=pd.DataFrame(r['selected_features']).sort_values('signed_attribution')
            ax.barh(range(len(v)),v.signed_attribution,color=[colors[0] if x>=0 else colors[1] for x in v.signed_attribution])
            ax.set_yticks(range(len(v)),[f'{e} / {j}' for e,j in zip(v.event_id,v.feature_index)]);ax.set(xlabel='Signed factual Gradient × Difference',ylabel='Event ID / raw coordinate');ax.set_title(f'{ds} · query {r["query_id"]} · seed {r["seed"]}')
        save(f,n+'_example')
    f,axs=panels('Large historical pools · registered widths 576 and 1,152')
    for ds,ax in zip(DS,axs):
        z=main[(main.dataset==ds)&(main.d>=576)].groupby('method').mean(numeric_only=True).loc[['P4','P2','matched','wrap_ig']]
        z[['panel','unseen']].plot.bar(ax=ax,rot=0);ax.set(xlabel='Frozen method',ylabel='Mean retained-logit error');ax.legend()
    save(f,'20_summary')
if __name__=='__main__':main()
