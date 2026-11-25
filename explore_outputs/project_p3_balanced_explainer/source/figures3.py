from common3 import *
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
plt.rcParams.update({'figure.dpi':125,'savefig.dpi':170,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'font.size':9,'axes.titleweight':'bold','figure.facecolor':'white'})
def data(n):return pd.read_csv(OUT/f'tables/{n}.csv')
def save(fig,n,title):
    fig.suptitle(title,fontsize=13,fontweight='bold');fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/f'figures/{n}.png',bbox_inches='tight');plt.close(fig)
def panels():return plt.subplots(1,2,figsize=(9,3.9))
names={'P3':'P3 soft constraint','P2':'P2 retention','matched_policy':'Hard constraint','project_p':'Project P','owen':'Temporal Owen','gradient':'Local gradient','ig':'IG','mask_original':'Projected mask'}
chosen=['P3','P2','matched_policy','project_p','owen','gradient']
def byk(metric,title,n):
    f,axs=panels();d=data('test_by_k')
    for ax,ds in zip(axs,['wiki','reddit']):
        for m in chosen:
            z=d[(d.dataset==ds)&(d.method==m)];ax.plot(z.k,z[metric],'.-',label=names[m])
        ax.set(title=ds,xlabel='Selected raw features',ylabel=metric.replace('_',' '),xticks=K)
    axs[-1].legend(fontsize=7);save(f,n,title)
def compare(name,methods,metric,num,title):
    d=data(name);f,axs=panels()
    for ax,ds in zip(axs,['wiki','reddit']):
        z=d[d.dataset==ds].groupby('method')[metric].mean().reindex(methods).dropna()
        ax.barh(range(len(z)),z,color=['#23698c' if x in ('P3','full','combined') else '#7aa7a3' for x in z.index])
        ax.set(yticks=range(len(z)),yticklabels=[names.get(x,x.replace('_',' ')) for x in z.index],xlabel=metric.replace('_',' '),title=ds)
    save(f,num,title)
def main():
    dslist=['wiki','reddit'];d=data('test_summary')
    f,ax=plt.subplots(figsize=(9,3.7));steps=['Qualification','A · Joint objective','B · Cancellation','C · References','D · Search','E · Masks','F · Computation','Tournament','Combination','Refinement','Pruning','Confirmation']
    count=[2,10,10,10,10,10,10,8,6,6,8,28];ax.bar(range(len(steps)),count,color=['#4b938b' if i!=2 else '#bb8450' for i in range(len(count))]);ax.set(xticks=range(len(steps)),xticklabels=steps,ylabel='Distinct query links');ax.tick_params(axis='x',rotation=32);save(f,'01_tree','Executed stages and query coverage')
    f,ax=plt.subplots(figsize=(8.6,3.4));ax.axis('off')
    for y,method,labels in [(.73,'P2',['Factual gradient','Keep probes','Conditional refresh','Retention selection']),(.31,'P3',['Factual gradient','Keep + remove probes','Two exchange rounds','Shortfall-penalized selection'])]:
        ax.text(0,y,method,weight='bold',transform=ax.transAxes)
        for i,s in enumerate(labels):
            x=.16+i*.235;ax.text(x,y,s,fontsize=8,ha='center',va='center',bbox=dict(boxstyle='round,pad=.55',fc='#e2f1ee',ec='#548980'),transform=ax.transAxes)
    save(f,'02_architectures','Frozen algorithms · conceptual comparison')
    byk('in_mean','Native retention error across feature budgets','03_sufficiency');byk('suppression','Mean target-oriented logit suppression','04_comprehensiveness')
    f,axs=panels()
    for ax,ds in zip(axs,dslist):
        z=d[(d.dataset==ds)&(d.method!='unpruned')];ax.scatter(z.in_mean,z.attain,c=np.log10(z.worlds),cmap='viridis')
        for m in ['P3','P2','matched_policy','owen','mask_original']:
            row=z[z.method==m].iloc[0];ax.annotate(names[m],(row.in_mean,row.attain),fontsize=7)
        ax.set(xlabel='Panel retention error ↓',ylabel='Floor attainment ↑',title=ds,ylim=(-.02,1.08))
    save(f,'05_frontier','Retention and minimum suppression · independent queries')
    f,axs=panels();t=data('cancellation')
    for ax,ds in zip(axs,dslist):
        z=t[t.dataset==ds];ax.scatter(z.cancel,z.unseen,s=7,alpha=.27);ax.set(xlabel='Complement singleton cancellation',ylabel='Unseen retention error',title=ds)
    save(f,'06_cancellation','Development associations · repeated masks within queries')
    f,axs=panels()
    for ax,ds in zip(axs,dslist):
        z=d[(d.dataset==ds)&d.method.isin(chosen)].set_index('method')
        z[['in_mean','out_mean','out_tail']].rename(index=names,columns={'in_mean':'Panel','out_mean':'Unseen','out_tail':'Unseen CVaR75'}).plot.bar(ax=ax,rot=36);ax.set(title=ds,ylabel='Retention error',xlabel='')
    save(f,'07_reference','Generalization to eight value-disjoint references')
    f,axs=panels();t=data('search_prefixes')
    for ax,ds in zip(axs,dslist):
        for k,z in t[t.dataset==ds].groupby('k'):
            w=z.groupby('depth').in_mean.mean();ax.plot(w.index,w.values,'o-',label=f'k={k}')
        ax.set(title=ds,xlabel='Completed exchange rounds',ylabel='Panel retention error',xticks=[0,1,2])
    axs[-1].legend();save(f,'08_convergence','Hard-constrained exchange on development queries')
    f,axs=panels();t=data('mask_diagnostics')
    for ax,ds in zip(axs,dslist):
        z=t[t.dataset==ds];ax.scatter(z.continuous,z.rounded,c=z.k,cmap='viridis');mx=max(z.continuous.max(),z.rounded.max());ax.plot([0,mx],[0,mx],'k--',lw=.7);ax.set(title=ds,xlabel='Fractional mask error',ylabel='Top-k native error')
    save(f,'09_masks','Rounding error on the two optimized reference worlds')
    compare('supplement',['singleton_signed','pair_corrected'],'suppression','10_interactions','Signed singleton selection with measured pair corrections')
    for i,axis,label in [('11_worlds','worlds','Selection worlds'),('12_latency','warm_s','Warm seconds including verification')]:
        f,axs=panels()
        for ax,ds in zip(axs,dslist):
            z=d[(d.dataset==ds)&(d.method!='unpruned')];ax.scatter(z[axis],z.out_mean,s=28);ax.set_xscale('log');ax.set(title=ds,xlabel=label,ylabel='Unseen mean error')
            for m in ['P3','P2','owen','gradient']:
                row=z[z.method==m].iloc[0];ax.annotate(names[m],(row[axis],row.out_mean),fontsize=7)
        save(f,i,'Reference fidelity and computation · independent queries')
    compare('tournament_summary',['A_soft','A_hard','C_population','D_pair','E_hybrid','F_stop','P2'],'attain','13_tournament','Branch tournament · floor attainment at fixed cardinalities')
    compare('combine_summary',['winner','component','combined'],'out_mean','14_combination','Combination cohort · transfer to withheld donors')
    compare('prune_all',['full','minus_one_probe','minus_one_round','minus_smaller_panel','minus_no_feedback','minus_no_constraint'],'out_mean','15_pruning','Backward elimination · final policy retained the full configuration')
    compare('test_summary',chosen+['ig','ablation','mask_original'],'out_mean','16_benchmark','Frozen subset selectors and ranking baselines')
    byk('out_tail','Upper-tail unseen error by model and budget','17_datasets')
    f,axs=panels()
    for ds,ax in zip(dslist,axs):
        ex=read(next((OUT/'examples').glob(ds+'_*.json')));features=ex['selected_features'];ax.barh(range(8),[v['signed_attribution'] for v in features]);ax.set(yticks=range(8),yticklabels=[f"{v['event_id']} / {v['feature_index']}" for v in features],title=f"{ds} query {ex['query_id']}",xlabel='Factual gradient × mean-reference difference')
    save(f,'18_addresses','Released explanations · original event ID / raw coordinate')
    f,axs=panels();t=data('test_by_query')
    for ds,ax in zip(dslist,axs):
        z=t[t.dataset==ds].pivot(index='query',columns='method',values='out_mean');v=(z.P3-z.P2).sort_values();ax.bar(range(len(v)),v,color=np.where(v>0,'#ba7046','#47867e'));ax.set(title=ds,xlabel='Queries sorted by paired difference',ylabel='P3 − P2 unseen error');ax.axhline(0,color='black',lw=.7)
    save(f,'19_failures','Paired transfer errors · positive values favor P2')
if __name__=='__main__':main()
