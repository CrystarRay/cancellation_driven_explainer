from base import *
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'figure.figsize':(8,4.6),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','pdf.fonttype':42})
def read(key):return pd.read_csv(ROOT/f'tables/{key}.csv')
def finish(fig,name,title):
    fig.suptitle(title,ha='left',x=.08,fontsize=13,fontweight='bold')
    fig.tight_layout();fig.savefig(ROOT/f'figures/{name}.pdf');fig.savefig(ROOT/f'figures/{name}.png',dpi=180);plt.close(fig)
def panels():return plt.subplots(1,2,figsize=(10,4.4))
names=['final','project_p','refresh','gradient','owen_search','p_fixed40']
labels=['P2','Project P','Refresh','Gradient','Owen search','Fixed 40']
colors=['#14756d','#ba6044','#697691','#b38f41','#785580','#60686c']
def main():
    d=read('all_metrics');b=read('test_by_k');s=read('test_summary');dev=read('development');probes=read('probes')
    fig,ax=plt.subplots(figsize=(8,4));g=d[d.phase.isin(['dev','refine'])].groupby('method').selection_worlds.mean()
    counts={i:len([m for m in g.index if m.startswith(i+'_')]) for i in 'ABCDEF'}
    ax.bar(list(counts),list(counts.values()),color='#24736e');ax.set(xlabel='Executed development branch',ylabel='Measured solver variants');ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.text(.02,.93,'Development → combination (6 links) → pruning (8) → confirmation (32)',transform=ax.transAxes)
    finish(fig,'01_tree','Executed branches and cohort transitions')
    for idx,col,title,y in [('02','in_worst','Worst-panel retention by selected feature count','Absolute logit error'),('03','suppression','Predicted-class suppression by selected feature count','Mean signed suppression')]:
        fig,axs=panels()
        for ax,(ds,g) in zip(axs,b.groupby('dataset',sort=False)):
            for n,label,c in zip(names,labels,colors):
                a=g[g.method==n].sort_values('k');ax.plot(a.k,a[col],'-o',color=c,label=label)
            ax.set(title=ds,xlabel='Selected original coordinates',ylabel=y,xticks=list(BUDGETS))
        axs[-1].legend(fontsize=7);finish(fig,idx+'_budget',title)
    fig,axs=panels()
    for ax,(ds,g) in zip(axs,s.groupby('dataset')):
        ax.scatter(g.in_worst,g.minsup,color='#b2bbbb')
        for n,l,c in zip(names,labels,colors):
            z=g[g.method==n].iloc[0];ax.scatter(z.in_worst,z.minsup,label=l,color=c)
        a=g.sort_values('in_worst');a=a[a.minsup>=a.minsup.cummax()];ax.step(a.in_worst,a.minsup,where='post',color='#416071',lw=1)
        ax.set(xlabel='Worst-panel retained error ↓',ylabel='Minimum panel suppression ↑',title=ds)
    axs[-1].legend(fontsize=7);finish(fig,'04_pareto','Measured retention–suppression frontier')
    fig,axs=panels()
    for ax,(ds,g) in zip(axs,s.groupby('dataset')):
        z=g.set_index('method').loc[names];x=np.arange(len(z));ax.bar(x-.2,z.in_mean,.4,label='Panel');ax.bar(x+.2,z.out_mean,.4,label='Unseen');ax.set_xticks(x,labels,rotation=35,ha='right');ax.set(title=ds,ylabel='Mean absolute retention error')
    axs[0].legend();finish(fig,'05_references','Changing to eight distinct empirical replacements')
    fig,axs=panels()
    for ax,(ds,g) in zip(axs,probes[(probes.phase=='dev')&(probes.method=='C_three')].groupby('dataset')):
        v=g.copy();v['best']=v.groupby(['query','k']).error.cummin();a=v.groupby('step').best.mean();ax.plot(a.index,a,'o-',color=colors[0]);ax.set(xlabel='Native candidate masks',ylabel='Verified incumbent error',title=ds)
    finish(fig,'06_search','Incumbent improvement through three exchange rounds')
    fig,axs=panels()
    for ax,(ds,g) in zip(axs,read('continuous_discrete').query("phase=='dev'").groupby('dataset')):
        a=g.groupby('method')[['relaxed','rounded']].mean();a.plot.bar(ax=ax,rot=0);ax.set(title=ds,ylabel='Worst-panel error',xlabel='')
    finish(fig,'07_mask','Continuous mask endpoint and verified discrete subset')
    fig,axs=panels()
    for ax,(ds,g) in zip(axs,dev.groupby('dataset')):
        a=g.set_index('method').loc[['project_p','E_pairs','E_random']];ax.bar(['Single swap','Double swap','Random double'],a.out,color=colors[:3]);ax.set(title=ds,ylabel='Unseen-reference mean error')
    finish(fig,'08_group','Group proposals at 22 logical selection worlds')
    for ix,col,xlab in [('09','selection_worlds','Logical selection worlds'),('10','total_warm','Selection + verification seconds')]:
        fig,axs=panels()
        for ax,(ds,g) in zip(axs,s.groupby('dataset')):
            for n,l,c in zip(names,labels,colors):
                z=g[g.method==n].iloc[0];ax.scatter(z[col],z.out_mean,color=c,label=l,s=58)
            ax.set(xscale='log',xlabel=xlab+' (log scale)',ylabel='Unseen-reference mean error',title=ds)
        axs[-1].legend(fontsize=7);finish(fig,ix+'_cost','Reference transfer at measured computational cost')
    fig,ax=plt.subplots(figsize=(9,5));t=read('tournament').sort_values('relative_unseen');ax.bar(np.arange(len(t)),t.relative_unseen,color=np.where(t.eligible,'#187970','#b8c4c4'));ax.axhline(1,color='k',lw=.7);ax.set_xticks(np.arange(len(t)),t.method,rotation=65,ha='right',fontsize=7);ax.set_ylabel('Unseen error relative to Project P');finish(fig,'11_tournament','Development ranking • dark bars cleared feasibility screens')
    fig,axs=panels()
    for ax,(ds,g) in zip(axs,s.groupby('dataset')):
        z=g.set_index('method').loc[['full','final']];ax.bar(['Full','After pruning'],z.in_worst,color=colors[:2]);ax.set(title=ds,ylabel='Independent worst-panel error');ax.text(.5,.9,'Same retained components',ha='center',transform=ax.transAxes)
    finish(fig,'12_pruning','Backward elimination retained the full combination')
    fig,axs=panels()
    for ax,(ds,g) in zip(axs,read('pruning').groupby('dataset')):
        z=g.set_index('method').loc[['full','no_stop','no_refresh','no_feedback','one_round','panel_one']];ax.bar(range(len(z)),z.inside,color=colors);ax.set_xticks(range(len(z)),z.index,rotation=40,ha='right');ax.set(title=ds,ylabel='Pruning cohort worst-panel error')
    finish(fig,'13_ablation','Removing one component at a time')
    fig,axs=panels()
    for ax,(ds,g) in zip(axs,s.groupby('dataset')):
        z=g.set_index('method').loc[['final','project_p','owen','owen_search','ig','ablation','mask_optimizer']];ax.barh(z.index,z.in_worst,color='#2d726c');ax.set(title=ds,xlabel='Verified worst-panel retention error')
    finish(fig,'14_comparison','Feature allocation, selection and native baselines')
    f=sorted((ROOT/'examples').glob('wiki_*_11.json'))[0];ex=load(f);v=ex['selected_features'];fig,ax=plt.subplots();ax.barh([f"{a['event_id']} / {a['feature_index']}" for a in v],[a['signed_attribution'] for a in v],color=colors[0]);ax.axvline(0,color='k',lw=.6);ax.set_xlabel('Signed factual-gradient estimate versus the fitting mean');finish(fig,'15_example',f"Wikipedia query {ex['query_id']} • historical event / raw column")
    fig,axs=panels()
    for ax,(ds,g) in zip(axs,read('test_by_query').query("method=='final'").groupby('dataset')):
        g=g.sort_values('query');ax.plot(g['query'],g.in_mean,'o-',label='Fitting panel');ax.plot(g['query'],g.out_mean,'s-',label='Unseen donors');ax.set(title=ds,xlabel='Chronological query ID',ylabel='Retained logit error');ax.tick_params(axis='x',labelrotation=25)
    axs[-1].legend(fontsize=8);finish(fig,'16_failures','Query-level reference transfer, including failures')
if __name__=='__main__':main()
