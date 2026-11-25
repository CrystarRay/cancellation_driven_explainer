"""Rebuild compact plot tables from archived native model outputs; no inference."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]/'explore_outputs'
X=ROOT/'final_cross_model_historical_feature_explainer'
P=ROOT/'project_p6_retained_state_search'
B=ROOT/'project_p6b_full_sota_benchmark'
D=OUT/'data'
D.mkdir(exist_ok=True)
KEY=['dataset','model','seed','query','d','k']
def save(name,frame):
    frame.to_csv(D/(name+'.csv'),index=False)
def check_native(df,root,prune=False):
    biggest=0.
    by=['stage','dataset']+([] if prune else ['model'])+['seed','query','d']
    count=0
    for key,rows in df.groupby(by,sort=False):
        v=dict(zip(by,key))
        loc=(f"{v['dataset']}_{v['query']}_{v['seed']}_{v['d']}" if prune else
             f"{v['dataset']}_{v['model']}_{v['seed']}_{v['query']}_{v['d']}")
        with np.load(root/'runs'/v['stage']/loc/'native.npz') as native:
            cols=native['cols']
            assert len(np.unique(cols))==v['d']
            keep=native['keep'][rows['index'].to_numpy()]
            assert keep.shape==(len(rows),11)
            err=np.abs(keep-float(native['y']))
            for column,values in [('panel',err[:,:3].mean(1)),('unseen',err[:,3:].mean(1))]:
                delta=np.max(np.abs(values-rows[column].to_numpy()))
                assert delta<1e-11,(v,column,delta)
                biggest=max(biggest,delta)
                df.loc[rows.index,column]=values
        count+=1
    return {'archives':count,'rows':len(df),'max_abs_difference':biggest}
def interval(vals):
    a=np.asarray(vals)
    rng=np.random.default_rng(684)
    return np.quantile(a[rng.integers(len(a),size=(12000,len(a)))].mean(1),[.025,.975])

df=pd.read_csv(X/'tables/measurements.csv')
assert not df.duplicated(KEY+['method']).any()
audit={'cross_model':check_native(df,X)}
pr=pd.read_csv(P/'tables/prune.csv')
audit['pruning']=check_native(pr,P,True)
save('pruning',pr[['dataset','seed','query','d','k','method','panel','unseen']])
coverage=pd.read_csv(X/'tables/coverage.csv')
save('coverage',coverage)
full=df.merge(coverage.query("coverage=='Full'")[['dataset','model','method']],validate='many_to_one')
for filename,extra in [('means',[]),('by_k',['k']),('by_width',['d']),('query_means',['query'])]:
    cols=['dataset','model','method']+extra
    per_link=full.groupby(list(dict.fromkeys(cols+['query'])),as_index=False)[['panel','unseen']].mean()
    save(filename,per_link.groupby(cols,as_index=False)[['panel','unseen']].mean())
# Pointwise bands for presentation curves. Resample target links as complete clusters.
curve_methods=['P6','gradient_search','ig_search','owen_complete_search']
curve_rows=[]
for axis in ['k','d']:
    eligible=full[full.method.isin(curve_methods) & full.dataset.isin(['wiki','reddit'])]
    units=eligible.groupby(['dataset','model','method',axis,'query'],as_index=False).panel.mean()
    for (ds,model,method,value),g in units.groupby(['dataset','model','method',axis]):
        assert len(g)==24
        lo,hi=interval(g.sort_values('query').panel)
        curve_rows.append(dict(axis=axis,dataset=ds,model=model,method=method,value=value,
                               queries=len(g),mean=g.panel.mean(),lo=lo,hi=hi))
save('curve_intervals',pd.DataFrame(curve_rows))
p6=df.query("method=='P6'")
greedy=df.query("method=='forward_high' and dataset!='uci'").merge(p6,on=KEY,validate='one_to_one',suffixes=('_greedy','_p6'))
save('matched_greedy',greedy[KEY+['panel_greedy','panel_p6']])
checks=[]
targets=[('wiki','TGN',.02666,.03007),('wiki','TGAT',.07172,.09076),('reddit','TGN',.04137,.04549),('reddit','TGAT',.28537,.35754)]
for ds,model,pt,gt in targets:
    data=full.query('dataset==@ds and model==@model').groupby('method').panel.mean()
    a,b=data['P6'],data['gradient_search']
    assert abs(a-pt)<.000005 and abs(b-gt)<.000005
    checks.append(dict(dataset=ds,model=model,p6=a,gradient_search=b,reduction_pct=100*(1-a/b)))
save('main_checks',pd.DataFrame(checks))
paired=pd.read_csv(X/'tables/paired.csv').query("metric in ['panel','unseen']").copy()
for i,r in paired.query("dataset!='uci' and baseline in ['gradient_search','ig_search','owen_complete_search','P2'] and metric=='panel'").iterrows():
    z=df.query('dataset==@r.dataset and model==@r.model and method==@r.baseline').merge(p6,on=KEY,validate='one_to_one',suffixes=('_b','_p'))
    a=(z.panel_p-z.panel_b).groupby([z.window_p,z['query']]).mean()
    qci=interval(a);bci=interval(a.groupby(a.index.get_level_values(0)//4).mean())
    np.testing.assert_allclose([a.mean(),*qci,*bci],r[['difference','lo','hi','block_lo','block_hi']].astype(float),atol=1e-12,rtol=0)
save('paired',paired)
clocks=[]
for file in sorted((X/'tables/clocks').glob('*.json')):
    j=json.loads(file.read_text())
    assert len(j['panel'])==len(j['queries'])==4
    clocks.append({k:j[k] for k in ['dataset','model','method','seed','d','k','cold_process_s','amortized_four_s','peak_mib']}|
                  dict(queries=' '.join(map(str,j['queries'])),panel=np.mean(j['panel'])))
clock=pd.DataFrame(clocks);clock['frontier']=False
for _,g in clock.groupby(['dataset','model']):
    assert g.queries.nunique()==1
    for i,r in g.iterrows():
        dominated=(g.amortized_four_s.le(r.amortized_four_s)&g.panel.le(r.panel)&(g.amortized_four_s.lt(r.amortized_four_s)|g.panel.lt(r.panel)))
        clock.loc[i,'frontier']=not dominated.any()
save('runtime',clock)
old=pd.read_csv(B/'tables/settings.csv',low_memory=False).query("method=='P6' and phase=='main'")
save('historical_p6b',old.groupby('dataset').agg(settings=('panel','size'),links=('query','nunique'),panel=('panel','mean')).reset_index())
audit['p6b_source_rows']=len(old)
audit['sha256']={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [X/'tables/measurements.csv',X/'tables/paired.csv',X/'tables/coverage.csv',P/'tables/prune.csv',B/'tables/settings.csv']}
(D/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(audit)
