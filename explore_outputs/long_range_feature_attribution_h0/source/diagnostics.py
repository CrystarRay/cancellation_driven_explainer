"""Mechanistic contrasts and checked invariants over locked H0 score files."""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from analysis_h0 import ROOT,OUT,MS,ci
def main():
    effects=[];trace=[];decomps=[]
    for p in sorted((ROOT/'runs/test').glob('seed*/*/*')):
        seal=json.loads((p/'seal.json').read_text());meta={k:seal[k] for k in ('seed','query','category')}
        with np.load(p/'effects.npz') as z,np.load(p/'scores.npz') as sc:
            y=z['singleton'];active=sc['x']!=sc['ref'];mag=abs(y)
            for m in MS:
                a=sc[m];err=abs(a-y)
                effects.append(dict(**meta,method=m,active=active.sum(),error_l1=err.sum(),effect_l1=mag.sum(),active_spearman=spearmanr(abs(a[active]),mag[active]).statistic if np.ptp(a[active]) and np.ptp(mag[active]) else np.nan))
            # Signed singleton errors along the whole-row reference path need not sum to zero.
            decomps.append(dict(**meta,reference_delta=float(z['original']-z['reference']),singletons_sum=y.sum(),ig_error_sum=(sc['ig']-y).sum(),interaction_gap=float(z['original']-z['reference']-y.sum()),integral_residual=float(sc['ig'].sum()-(z['original']-z['reference']))))
    a=pd.DataFrame(effects);a.to_csv(OUT/'active_scores.csv',index=False)
    v=a.groupby(['category','method']).agg(sum_abs_error=('error_l1','sum'),sum_abs_effect=('effect_l1','sum'),active_only_rho=('active_spearman','mean'),active_mean=('active','mean')).reset_index()
    v['pooled_relative_mae']=v.sum_abs_error/v.sum_abs_effect.replace(0,np.nan);v.to_csv(OUT/'pooled_accuracy.csv',index=False)
    d=pd.DataFrame(decomps);d.to_csv(OUT/'credit_target_gap.csv',index=False)
    z=pd.read_csv(OUT/'test_accuracy.csv');g=z[z.category.isin(['short','long'])]
    neighbors=g[g.endpoint_paths.eq(0)&g.neighbor_paths.gt(0)]
    for m,s in neighbors.groupby('method'):
        for metric in ['relative_mae','mae','overlap']:
            w=s.pivot(index=['query','seed'],columns='category',values=metric)
            diff=w.get('long',np.nan)-w.short
            v=diff.dropna().groupby('query').mean()
            mu,lo,hi=ci(v);trace.append(dict(method=m,metric=metric,mean=mu,lower=lo,upper=hi,queries=len(v)))
    pd.DataFrame(trace).to_csv(OUT/'matched_neighbor_only.csv',index=False)
    p=pd.read_csv(OUT/'test_games.csv');paths=pd.read_csv(ROOT/'audit/independent_path_counts.csv').query("split=='test'")
    cnt=paths.groupby('category')[['age','path_count','min_depth','max_depth','source_earlier_events','dest_earlier_events']].median()
    t=p.query("category!='two'").groupby('category')[['singleton_l1','reference_distance','total_grad','memory_grad','readout_grad','joint_minus_additive']].median()
    cnt.join(t).to_csv(OUT/'confounding_by_depth.csv')
if __name__=='__main__':main()
