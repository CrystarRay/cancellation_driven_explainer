"""Analyze prelocked group requests while retaining all predictors and null effects."""
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from workload import ROOT, METHODS, panels

OUT=ROOT/'tables'
def interval(values):
    values=np.asarray(values,float);values=values[np.isfinite(values)]
    if not len(values):return [np.nan]*3
    rng=np.random.default_rng(60219)
    draws=values[rng.integers(0,len(values),(5000,len(values)))].mean(1)
    return [np.mean(values),*np.quantile(draws,[.025,.975])]
def corr(a,b):
    return spearmanr(a,b).statistic if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan
def metrics(s,m):
    y=s.exact.to_numpy();a=s[m].to_numpy();err=a-y
    return dict(n=len(s),mae=np.mean(abs(err)),bias=np.mean(err),
                relative_mae=sum(abs(err))/max(1e-6*len(y),sum(abs(y))),
                signed_rho=corr(a,y),sign=np.mean(np.sign(a[abs(y)>1e-6])==np.sign(y[abs(y)>1e-6])) if (abs(y)>1e-6).any() else np.nan)
def write(split,name,rows):
    pd.DataFrame(rows).to_csv(OUT/f'{split}_{name}.csv',index=False)
def aggregate(data,keys):
    out=[]
    for group,s in data.groupby(keys):
        if not isinstance(group,tuple):group=(group,)
        for m in METHODS:
            out.append(dict(**dict(zip(keys,group)),method=m,**metrics(s,m)))
    return pd.DataFrame(out)
def run(split):
    games=[];groups=[];sels=[];cost=[]
    for p in panels(split):
        for seed in ([11] if split=='dev' else [11,29,47]):
            meta={k:p[k] for k in ('query','panel')};meta['seed']=seed
            folder=ROOT/'runs'/split/str(p['query'])/f'seed{seed}'/p['panel']
            z=np.load(folder/'predictions.npz');e=np.load(folder/'exact.npz');cs=json.loads((folder/'cost.json').read_text())
            costs=pd.read_csv(folder/'attribution_cost.csv');seal=json.loads((folder/'seal.json').read_text())
            assert np.array_equal(z['ids'],e['ids'])
            actual=e['effects'];b=z['bits'];sg=z['singletons_credit'];sel=json.loads((folder/'selections.json').read_text())
            I=b@sg-actual;mass=b@abs(sg)
            material=abs(I)>np.maximum(1e-6,.1*np.maximum(abs(actual),mass))
            for i,g in enumerate(p['groups']):
                row=dict(**meta,**g,novel=z['novel'][i],exact=actual[i],singleton_mass=mass[i],
                         material_effect=abs(actual[i])>1e-6,interaction=I[i],material_interaction=material[i],
                         reference_distance=np.linalg.norm((z['x']-z['ref'])*b[i]),
                         extreme_features=b[i,[0,1,8,9]].sum())
                row.update({m:z[m][i] for m in METHODS});groups.append(row)
            for k,rec in sel.items():
                ix=(b.sum(1)==int(k))&z['novel'];opt=max(abs(actual[ix]))
                for m,chosen in rec.items():
                    ind=int(chosen[np.argmax(abs(actual[chosen]))]) if isinstance(chosen,list) else chosen
                    assert ix[ind]
                    sels.append(dict(**meta,k=int(k),method=m,mask=int(z['ids'][ind]),signed=actual[ind],
                       abs_effect=abs(actual[ind]),oracle=opt,regret=opt-abs(actual[ind]),
                       fraction=abs(actual[ind])/opt if opt>1e-6 else np.nan))
            for r in costs.to_dict('records'):cost.append(dict(**meta,**r))
            for m,s in [('batched_exact',cs['batched']),('serial_exact',cs['serial'])]:
                cost.append(dict(**meta,method=m,seconds=s,forward_rows=len(actual)+1,
                  forward_batches=(len(actual)+1 if m=='serial_exact' else cs['forward_batches']),backwards=0,gradient_rows=0,requests=len(actual)+1))
            games.append(dict(**meta,**cs,score_build=seal['build'],score_rss=seal['rss_kib'],n_updates=seal['updates'],
              n_commits=seal['commits'],ig_doubling=seal['quad'].get('doubling_l1',np.nan),groups=len(actual),unseen=z['novel'].sum()))
    g=pd.DataFrame(groups);d=g[g.novel];s=pd.DataFrame(sels);c=pd.DataFrame(cost)
    for name,v in [('groups',g),('selection',s),('cost',c),('games',games)]:write(split,name,v)
    for name,cols in [('by_query',['query','seed']),('by_panel',['panel','query','seed']),
                      ('by_size',['size','query','seed']),('by_scope',['scope','query','seed'])]:
        v=aggregate(d,cols);write(split,name,v)
    main=aggregate(d,['query','seed'])
    # Equal weight to each checkpoint then equal weight to each query.
    rows=[]
    for m,t in main.groupby('method'):
        for metric in ('mae','relative_mae','bias','signed_rho','sign'):
            q=t.groupby('query')[metric].mean();avg,lo,hi=interval(q)
            rows.append(dict(method=m,metric=metric,mean=avg,lower=lo,upper=hi,queries=len(q.dropna())))
    write(split,'summary',rows)
    paired=[]
    for metric in ('mae','relative_mae','signed_rho'):
        w=main.pivot(index=['query','seed'],columns='method',values=metric)
        for m in METHODS:
            v=(w[m]-w.singletons).groupby('query').mean();mean,lo,hi=interval(v)
            paired.append(dict(method=m,baseline='singletons',metric=metric,mean=mean,lower=lo,upper=hi))
    write(split,'paired',paired)
    pairs=d[d['size']==2].copy()
    inter=[]
    for (q,sid),t in pairs.groupby(['query','seed']):
        for name in [*METHODS,'zero']:
            pred=np.zeros(len(t)) if name=='zero' else (t.singletons-t[name]).to_numpy()
            truth=t.interaction.to_numpy();ok=t.material_interaction.to_numpy()
            inter.append(dict(query=q,seed=sid,method=name,n=len(t),material=int(ok.sum()),
                interaction_mae=np.mean(abs(truth-pred)),mean_signed=truth.mean(),mean_abs=np.mean(abs(truth)),
                signed_bias=np.mean(pred-truth),material_sign=(np.sign(truth[ok])==np.sign(pred[ok])).mean() if ok.any() else np.nan))
    write(split,'interaction',inter)
    cirows=[]
    for (panel,size),t in d.groupby(['panel','size']):
        for metric in ['material_effect','material_interaction','interaction']:
            u=t.groupby(['query','seed'])[metric].mean().groupby('query').mean()
            mean,lo,hi=interval(u);cirows.append(dict(panel=panel,size=size,metric=metric,mean=mean,lower=lo,upper=hi))
    write(split,'functional_intervals',cirows)
if __name__=='__main__':run(sys.argv[1])
