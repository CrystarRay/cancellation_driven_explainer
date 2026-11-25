"""Analysis of locked H0 games, retaining all zero, tied, and weak-effect cases."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'tables'
CATS=['direct','short','medium','long','mixed'];MS=['gradinput','midpoint','ig','ablation','temporal_owen','kernelshap','agop']
def ci(x):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    if len(x)==0:return [np.nan]*3
    rng=np.random.default_rng(190221)
    return [x.mean(),*np.quantile(x[rng.integers(len(x),size=(5000,len(x)))].mean(1),[.025,.975])]
def write(name,df):df.to_csv(OUT/(name+'.csv'),index=False)
def aggregate(split):
    structure=pd.read_csv(ROOT/'cohort.csv').query('split==@split').set_index(['query','category'])
    acc=[];sparse=[];cost=[];dose=[];other=[];pairlist=[]
    for p in sorted((ROOT/'runs'/split).glob('seed*/*/*')):
        seal=json.loads((p/'seal.json').read_text());meta={k:seal[k] for k in ['query','category','seed']}
        q,c=meta['query'],meta['category']
        if c!='two':
            info=structure.loc[q,c]
            meta.update({k:info[k] for k in ['event','min_depth','max_depth','age','path_count','endpoint_paths','neighbor_paths','direct_slots']})
        else:
            meta['event']=seal['events'][0];meta['second_event']=seal['events'][1]
        for filename,arr in [('metrics',acc),('sparse',sparse),('cost',cost)]:arr.append(pd.read_csv(p/(filename+'.csv')).assign(**meta))
        with np.load(p/'effects.npz') as eff,np.load(p/'scores.npz') as sc:
            j=eff['dose_features'];doses=eff['doses'];r=sc['ref'];x=sc['x']
            for i,t in enumerate(doses):
                actual=eff['dose_response'][:,i];pred=eff['observed_grad'][j]*(x-r)[j]*t
                dose.append(dict(**meta,dose=t,mae=np.abs(actual-pred).mean(),normalized_mae=np.abs(actual-pred).sum()/max(1e-12,np.abs(actual).sum()),max_abs_error=np.max(abs(actual-pred)),n=len(j)))
            for ij,dd,inter in zip(eff['pairs'],eff['pair_drop'],eff['interactions']):
                a,b=ij;pairlist.append(dict(**meta,a=a,b=b,interaction=inter,joint=float(eff['original'])-dd,single_a=eff['singleton'][a],single_b=eff['singleton'][b]))
            true=eff['singleton'];eps=1e-7
            other.append(dict(**meta,original=float(eff['original']),reference=float(eff['reference']),joint=float(eff['original']-eff['reference']),sum_singletons=sum(true),joint_minus_additive=float(eff['original']-eff['reference']-sum(true)),singleton_l1=abs(true).sum(),singleton_l2=np.linalg.norm(true),singleton_max=max(abs(true)),unchanged_values=(x==r).sum(),weak=int(max(abs(true))<eps),zero_signal=int(np.all(true==0)),memory_grad=np.linalg.norm(eff['memory_grad']),readout_grad=np.linalg.norm(eff['readout_grad']),total_grad=np.linalg.norm(eff['observed_grad']),reference_distance=np.linalg.norm(x-r),sampled_pair_mean_abs=np.abs(eff['interactions']).mean(),sampled_pair_max=np.max(np.abs(eff['interactions'])),build_s=seal['build_s'],eval_s=json.loads((p/'assessment.json').read_text())['seconds'],peak_kib=seal['rss_kib']))
    acc,sparse,cost=pd.concat(acc,ignore_index=True),pd.concat(sparse,ignore_index=True),pd.concat(cost,ignore_index=True)
    for name,z in [('accuracy',acc),('sparse',sparse),('cost',cost),('doses',pd.DataFrame(dose)),('pairs',pd.DataFrame(pairlist)),('games',pd.DataFrame(other))]:write(split+'_'+name,z)
    metrics=['mae','relative_mae','signed_rho','magnitude_rho','overlap','sign_agree','mean_abs_effect','n_material']
    outputs=[]
    for df,fields,measure in [(acc,['method','category'],metrics),(sparse,['method','category','k'],['comp','suff','sign_correct'])]:
        for key,part in df.groupby(fields):
            for m in measure:
                v=part.groupby('query')[m].mean()
                mean,lo,hi=ci(v)
                outputs.append(dict(**dict(zip(fields,key)),metric=m,mean=mean,lower=lo,upper=hi,median=part[m].median(),n_queries=v.notna().sum(),n_games=part[m].notna().sum()))
    write(split+'_depth',pd.DataFrame(outputs))
    write(split+'_by_seed',acc.groupby(['method','category','seed'])[metrics].mean().reset_index())
    write(split+'_by_query',acc.groupby(['method','category','query'])[metrics].mean().reset_index())
    diff=[]
    for method,part in acc.groupby('method'):
        for m in metrics:
            tab=part.pivot(index=['query','seed'],columns='category',values=m)
            for a,b in [('long','short'),('medium','short'),('long','medium')]:
                d=(tab[a]-tab[b]).groupby('query').mean().dropna()
                mu,l,u=ci(d)
                diff.append(dict(method=method,metric=m,new=a,old=b,diff=mu,lower=l,upper=u,queries=len(d),positive_fraction=(d>0).mean()))
    write(split+'_paired_depth',pd.DataFrame(diff))
    comps=[]
    for df,measures,k in [(acc,['relative_mae','mae','overlap'],0),(sparse.query('k==16'),['comp','suff'],16)]:
        for cat,part in df.groupby('category'):
            for m in measures:
                wide=part.pivot(index=['query','seed'],columns='method',values=m)
                for method in MS:
                    vals=(wide[method]-wide.gradinput).groupby('query').mean().dropna();av,l,u=ci(vals)
                    comps.append(dict(category=cat,method=method,baseline='gradinput',k=k,metric=m,diff=av,lower=l,upper=u))
    write(split+'_vs_gradinput',pd.DataFrame(comps))
    g=pd.DataFrame(other)
    write(split+'_depth_cost',cost.groupby(['category','method'])[['seconds','forward_rows','forward_batches','backwards','backward_rows']].median().reset_index())
    write(split+'_pathways',g.groupby('category')[['memory_grad','readout_grad','total_grad','reference_distance','singleton_l1','singleton_max','sampled_pair_max','sampled_pair_mean_abs']].mean().reset_index())
    # Within-query order: compare all recurrent-only strata using measured min depth,
    # with one Spearman coefficient per target and seed; controls remain descriptive.
    rr=[]
    for (m,q,s),grp in acc[acc.category.isin(['short','medium','long'])].groupby(['method','query','seed']):
        for metric in ('mae','relative_mae','overlap'):
            rho=spearmanr(grp.min_depth,grp[metric]).statistic if grp[metric].nunique()>1 else np.nan
            rr.append(dict(method=m,query=q,seed=s,metric=metric,spearman=rho))
    write(split+'_within_query_trend',pd.DataFrame(rr))
    return acc,sparse,cost
if __name__=='__main__':
    import sys
    aggregate(sys.argv[1])
