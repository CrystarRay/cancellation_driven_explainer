"""Render all project figures from saved native measurements. No model calls."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
def data(name): return pd.read_csv(root/'tables'/(name+'.csv'))
datasets=['wiki','reddit']
titles={'wiki':'Wikipedia · TGN','reddit':'Reddit · TGAT'}
colors=['#076b65','#cc712f','#446aaf','#9c4a67','#928333','#757575','#6c448b','#648594']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':125,'axes.prop_cycle':plt.cycler(color=colors)})
def fig(title):
    f,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    f.suptitle(title,fontweight='bold')
    for ds,ax in zip(datasets,axes): ax.set_title(titles[ds]);ax.grid(axis='y',alpha=.18)
    return f,axes
def save(f,name):
    f.savefig(root/'figures'/(name+'.png'),dpi=165,bbox_inches='tight');plt.close(f)
def bars(file,df,methods,metrics,title):
    f,axes=fig(title)
    for ds,ax in zip(datasets,axes):
        z=df[df.dataset.eq(ds)].groupby('method').mean(numeric_only=True).reindex(methods)
        w=.76/len(metrics)
        for j,(col,label) in enumerate(metrics):
            ax.bar(np.arange(len(z))+(j-(len(metrics)-1)/2)*w,z[col],w,label=label)
        ax.set_xticks(np.arange(len(z)),methods,rotation=32,ha='right');ax.set_ylabel(metrics[0][1]);ax.legend(fontsize=8)
    save(f,file)
def diagram(file,title,labels,caption):
    f,ax=plt.subplots(figsize=(10,4.2),layout='constrained');ax.axis('off');ax.set_title(title,fontweight='bold')
    for i,(label,body) in enumerate(labels):
        x=.02+i*.25
        ax.text(x,.76,label,transform=ax.transAxes,color=colors[i],fontsize=13,weight='bold')
        ax.text(x,.65,body,transform=ax.transAxes,va='top',linespacing=1.6)
        if i<3:ax.annotate('',xy=(x+.23,.24),xytext=(x+.02,.24),xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':colors[i],'lw':1.8})
    ax.text(.02,.06,caption,transform=ax.transAxes,fontsize=9)
    save(f,file)
def main():
    summ=data('confirmation'); byk=data('by_k'); obs=data('observations')
    dataset_counts=obs[(obs.phase=='test')&(obs.method=='P4')&(obs.d==72)].groupby('dataset')['query'].nunique()
    diagram('01_tree','Executed research tree',[
        ('Qualification','6 archived selections\n2 native parity checks\nExact 8- and 10-cell games'),
        ('Development','A  Discrete search\nB  Feedback surrogates\nC  Continuous masks\nD  Reference selection\nE  Compute allocation\nF  Attribution search'),
        ('Selection','4 links per dataset\n3 combination links\n4 separate pruning links\n6 removal tests'),
        ('Confirmation',f'{dataset_counts.wiki} Wikipedia links × 3 seeds\n{dataset_counts.reddit} Reddit links × 1 seed\n4 cardinalities\n192 primary cases')], 'Counts refer to measured cohorts. Methods share historical prefixes.')
    diagram('02_architecture','Frozen historical feature explainer · conceptual',[
        ('Native gradient','3 historical events\n72 raw coordinates\n1 factual backward'),
        ('Linear initialization','25 fitting references\nMinimize estimated\nomitted contribution\nExact cardinality k'),
        ('Native selection','3 reference logits\n2 incumbent exchanges\nAt most 2 probes/round\nKeep best measured set'),
        ('Verification','Keep and remove\n3 panel + 8 unseen rows\nSigned local estimates\nOriginal event IDs')], 'Independent references enter after selection. The benchmark also tests 8- and 96-coordinate pools.')
    exact=data('test_regret'); methods=['P4','P2','P3','matched','greedy','backward','gradient','owen_panel']
    f,axes=fig('Regret against exhaustive selection · independent eight-coordinate games')
    for ds,ax in zip(datasets,axes):
        for m,c in zip(methods,colors):
            v=exact[(exact.dataset==ds)&(exact.method==m)].iloc[0];ax.scatter(v.worlds,v.regret,c=c,label=m,s=45,alpha=.8)
        ax.set(xscale='log',xlabel='Selection worlds (log scale)',ylabel='Mean excess panel error (logits)');ax.legend(fontsize=8,ncol=2)
    save(f,'03_optimality')
    f,axes=fig('Exact retention–suppression tradeoff · first independent link, k = 4')
    for ds,ax in zip(datasets,axes):
        folder=sorted((root/'runs/test').glob(ds+'_*_8'))[0];a=np.load(folder/'oracle.npz');ix=np.array([int(i).bit_count()==4 for i in a['masks']])
        err=np.abs(a['keep'][ix,:3]-a['y']).mean(1);sup=np.sign(a['y'])*(a['y']-a['remove'][ix,:3]).mean(1)
        front=[i for i in np.argsort(err) if not np.any((err<=err[i])&(sup>=sup[i])&((err<err[i])|(sup>sup[i])))]
        ax.scatter(err,sup,alpha=.45,s=22);ax.plot(err[front],sup[front],'o-',ms=4,label='Nondominated subsets')
        z=pd.read_csv(folder/'metrics.csv')
        for m,mark in [('P4','*'),('P2','x')]:
            v=z[(z.method==m)&(z.k==4)].iloc[0];ax.scatter(v.panel,v.suppression,marker=mark,s=75,label=m)
        ax.set(xlabel='Mean panel retention error',ylabel='Mean signed suppression');ax.legend(fontsize=8)
    save(f,'04_exact_frontier')
    for n,col,y in [('05_sufficiency','panel','Mean absolute keep-logit error'),('06_suppression','suppression','Mean signed class suppression')]:
        f,axes=fig(y+' by feature budget')
        for ds,ax in zip(datasets,axes):
            for m in ['P4','P2','P3','matched','owen_panel']:
                z=byk[(byk.dataset==ds)&(byk.method==m)];ax.plot(z.k,z[col],'o-',label=m)
            ax.set(xlabel='Original feature coordinates',ylabel=y,xticks=[4,8,16,32]);ax.legend(fontsize=8)
        save(f,n)
    strict=data('strict_summary').query('d==72')[['dataset','method','unseen']].rename(columns={'unseen':'cross_cohort'})
    bars('07_references',summ.merge(strict,on=['dataset','method']),['P4','P2','matched','owen_panel'],[('panel','Panel error'),('unseen','Registered unseen'),('cross_cohort','Cross-cohort unseen')],'Reference transfer · independent native verification')
    for output,col,label in [('08_worlds','worlds','Selection worlds'),('09_latency','warm_s','Warm seconds including verification')]:
        f,axes=fig('Independent fidelity versus '+label.lower())
        for ds,ax in zip(datasets,axes):
            for m,c in zip(methods[:4]+['owen_panel','wrap_ig','gradient','ablation'],colors):
                v=summ[(summ.dataset==ds)&(summ.method==m)].iloc[0];ax.scatter(v[col],v.panel,color=c,s=45,label=m)
            ax.set(xlabel=label+' (log scale)',ylabel='Mean panel error',xscale='log',yscale='log');ax.legend(ncol=2,fontsize=8)
        save(f,output)
    probes=data('proposals');f,axes=fig('Incumbent convergence · independent full-size P4 runs')
    for ds,ax in zip(datasets,axes):
        s=probes[(probes.dataset==ds)&(probes.phase=='test')&(probes.method=='P4')&(probes.d==72)]
        v=s.groupby(['query','seed','k','stage']).incumbent.min().reset_index()
        for k,g in v.groupby('k'):
            z=g.groupby('stage').incumbent.mean();ax.plot(z.index,z,'o-',label=f'k={k}')
        ax.set(xlabel='Native search round (0 is initialization)',ylabel='Best measured mean panel error',xticks=[0,1,2]);ax.legend()
    save(f,'10_convergence')
    bars('11_forecasts',probes[(probes.phase=='dev')&(probes.d==72)&(probes.stage>0)],['control','B_static','B_current','B_ridge','B_trust'],[('forecast_error','Absolute forecast error')],'Exchange response prediction · development')
    masks=data('mask_rounding')
    bars('12_masks',masks[(masks.phase=='dev')&(masks.d==72)],['C_project','C_prox','C_seed2'],[('soft','Continuous error'),('rounded','Discrete error')],'Native fidelity before and after hardening · development')
    bars('13_tournament',data('select_summary'),['A_double','B_current','C_hybrid','D_bank','E_fast','wrap_owen','control'],[('panel','Mean panel error')],'Tournament · one representative per family and common control')
    bars('14_combination',data('combine_summary'),['incumbent','component','combined'],[('panel','Mean panel error'),('unseen','Unseen mean')],'Reference-bank start and double swaps · combination cohort')
    bars('15_pruning',data('prune_summary'),['full','shorter','one_probe','two_refs','simple_start','no_anchor','no_empty_replay'],[('panel','Mean panel error'),('unseen','Unseen mean')],'Backward elimination · pruning-only links')
    bars('16_prior',summ,['P','P2','P3','P4'],[('panel','Mean panel error'),('unseen','Unseen mean')],'Four generations of historical subset selection')
    bars('17_attribution',summ,['gradient','wrap_gradient','ig','wrap_ig','owen','wrap_owen','owen_panel','P4'],[('panel','Mean panel error')],'Attribution, common search wrapper and panel-guided Owen')
    f,axes=fig('P4 minus P2 · paired differences by independent link')
    pair=data('by_query')
    for ds,ax in zip(datasets,axes):
        z=pair[pair.dataset.eq(ds)].pivot(index='query',columns='method',values=['panel','unseen'])
        ax.axhline(0,color='#777',lw=1)
        for m in ['panel','unseen']:ax.plot(np.arange(len(z))+1,z[m].P4-z[m].P2,'o-',label=m)
        ax.set(xlabel='Chronological link within dataset',ylabel='P4 minus P2 error (logits)');ax.legend()
    save(f,'18_transfer')
    tests=obs[(obs.phase=='test')&(obs.d==72)&(obs.k==8)].pivot(index=['dataset','query','seed','k'],columns='method',values='panel')
    features=data('historical_features')
    for name,success in [('19_example_success',True),('20_example_failure',False)]:
        f,axes=fig('Historical explanation · '+('largest improvement' if success else 'largest deterioration')+' against P2 at k = 8')
        for ds,ax in zip(datasets,axes):
            z=tests.loc[ds];delta=z.P4-z.P2;q,seed,k=delta.idxmin() if success else delta.idxmax()
            h=features[(features.dataset==ds)&(features['query']==q)&(features.seed==seed)&(features.k==k)].sort_values('attribution')
            ax.barh(np.arange(k),h.attribution,color=[colors[0] if v>=0 else colors[1] for v in h.attribution])
            ax.set_yticks(np.arange(k),[f'{r.event} / {r.coordinate}' for r in h.itertuples()]);ax.set(ylabel='Historical event ID / coordinate',xlabel='Signed factual Gradient × Difference',title=f'{titles[ds]} · link {q}, seed {seed}\nP4 − P2 error {delta.loc[(q,seed,k)]:+.4g}')
        save(f,name)
if __name__=='__main__':main()
