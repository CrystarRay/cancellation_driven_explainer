"""Paired cluster inference and standalone-budget accounting for the locked study."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
D=Path(__file__).resolve().parents[1]
T=D/'tables'
ROSTER=['P2','P4','ordinary','gradient','midpoint','ig','wrap_ig','wrap_gradient','ablation','wrap_ablation','forward','author8','wrap_author8','perm_guided','mask']
RANK=['ig64','gradient','midpoint','ig','ablation','kernel','random_top','structural','recency','author8','author550','perm1','perm2','perm4']
SEARCH=['P6','P2','P4','ordinary','IG3_exchange','signed_balance','mask','forward','backward','perm_guided']+['wrap_'+m for m in ['ig64','gradient','midpoint','ig','ablation','author8','author550','perm1','perm2','perm4']]
MIX=['panel_'+m for m in ['gradient','midpoint','ig','ablation','author8']]
RANK+=MIX
SEARCH+=['wrap_'+m for m in MIX]
MET=['panel','worst','unseen','tail','out_worst','out_var','gap','suppression','absolute','worlds','grad_rows','back','verify_worlds','cold_native_factual_worlds','cold_parity_readouts','logical_standalone_worlds','acq_worlds','search_worlds','acq_s','search_s','selection_s','verify_s','setup_s','warm_s','online_s','total_s','peak_mib']
KEY=['dataset','query','seed','d','k']
def save(name,data):pd.DataFrame(data).to_csv(T/(name+'.csv'),index=False)
def read(f):return json.loads(f.read_text())
def load():
    parts=[];attempt=[];soft=[];val=[];attr=[]
    for ph in ['main','fresh']:
        for folder in sorted((D/'runs'/ph).iterdir()):
            ds,q,sd,d=folder.name.split('_');q,sd,d=map(int,[q,sd,d]);arch=D.parent/'project_p6_retained_state_search'/f'runs/test/{folder.name}/native.npz'
            for file in sorted(folder.glob('*/metrics.csv')):
                parent=file.parent;z=pd.read_csv(file)
                for a in read(parent/'attempts.json'):
                    attempt.append(dict(dataset=ds,query=q,seed=sd,d=d,phase=ph,**a))
                if not len(z):continue
                sels=read(parent/'selections.json')
                with np.load(parent/'native.npz') as u:
                    assert len(u['cols'])==d==len(set(u['cols'])) and (u['events']<q).all()
                    x=u['x'];refs=u['refs'];cols=u['cols'];y=float(u['y'])
                    assert len({v.tobytes() for v in refs[25:,cols]})==8 and not {v.tobytes() for v in refs[25:,cols]}&{v.tobytes() for v in refs[:25,cols]}
                    assert all(len(set(sels[v.tag]))==len(sels[v.tag])==v.k for v in z.itertuples())
                    e=abs(u['keep'][z['index']]-y)
                    assert np.allclose(e[:,:3].mean(1),z.panel) and np.allclose(e[:,3:].mean(1),z.unseen)
                    z['y']=y
                    if parent.name=='core':
                        a=u['refs'][25:,cols]
                        metrics=dict(eligible=d,donors=8,target=y,min_fit_distance=min(np.linalg.norm(a-v,axis=1).min() for v in refs[:25,cols]),avg_unseen_distance=np.linalg.norm(a-x[cols],axis=1).mean())
                        if ph=='main':
                            with np.load(arch) as v:
                                zz=pd.read_csv(arch.parent/'metrics.csv').set_index('tag')
                                err=[]
                                for row in z.itertuples():
                                    if row.tag in zz.index:
                                        index=int(zz.loc[row.tag,'index'])
                                        err.extend(max(abs(v[n][index]-u[n][row.index])) for n in ['keep','remove'])
                                metrics['max_archive_error']=max(err)
                            tr=read(parent/'traces.json')
                            for row in z[z.method=='mask'].itertuples():
                                mm=tr[row.tag]['info']['mask'];soft.append(dict(dataset=ds,query=q,seed=sd,d=d,k=row.k,soft=mm['final_soft'],discrete_worst=row.worst,discrete_mean=row.panel,iterations=len(mm['loss']),back=row.back,worlds=row.worlds))
                        val.append(dict(dataset=ds,query=q,seed=sd,d=d,phase=ph,**metrics))
                parts.append(z)
            if ph=='main' and (folder/'medium/scores.npz').exists() and (folder/'core/scores.npz').exists():
                with np.load(folder/'medium/scores.npz') as med,np.load(folder/'core/scores.npz') as core:
                    sing=med['ablation.4'];gr=core['gradient.4']
                    live=abs(sing)>1e-7
                    attr.append(dict(dataset=ds,query=q,seed=sd,d=d,gradient_singleton_mae=abs(gr-sing).mean(),active=int(live.sum()),sign_agreement=np.mean(np.sign(gr[live])==np.sign(sing[live])) if live.any() else np.nan,rank_r=spearmanr(abs(sing),abs(gr)).statistic if np.std(sing)*np.std(gr)>0 else np.nan))
    z=pd.concat(parts,ignore_index=True);assert not z.duplicated(KEY+['phase','method']).any()
    cl=pd.concat([pd.read_csv(f) for f in (D/'runs/main').glob('*/clocks.csv')],ignore_index=True).drop(columns=['worlds','back'])
    z=z.merge(cl,on=KEY+['method'],how='left')
    z['archive_or_first_selection_s']=z.selection_s
    use=z.clock_s.notna();z.loc[use,'selection_s']=z.loc[use,'clock_s'];z.loc[use & z.method.isin(RANK),'acq_s']=z.loc[use & z.method.isin(RANK),'clock_s']
    z['cold_native_factual_worlds']=1
    z['cold_parity_readouts']=z.dataset.eq('wiki').astype(int)
    z['logical_standalone_worlds']=z.worlds+z.verify_worlds+z.cold_native_factual_worlds
    z['search_worlds']=z.worlds-z.acq_worlds;z['search_s']=np.maximum(0.,z.selection_s-z.acq_s);z['gap']=z.unseen-z.panel;z['warm_s']=z.selection_s+z.verify_s;z['online_s']=z.setup_s+z.warm_s;z['peak_mib']=z.peak_kib/1024
    a=pd.read_csv(D.parent/'project_p6_retained_state_search/tables/census.csv')[['dataset','query','build_s']]
    fr=[dict(dataset=r['dataset'],query=r['query'],build_s=r['census']['build_s']) for r in read(D/'locks/fresh_pools.json')]
    z=z.merge(pd.concat([a,pd.DataFrame(fr)]),on=['dataset','query'],how='left')
    cost=read(D.parent/'project_p5_large_scale_feature_benchmark/tables/shared_cost.json')
    cache={v['checkpoint']['seed']:v['build_seconds'] for v in cost['caches']}
    z['prefix_build_s']=z.seed.map(cache).fillna(0);z['reference_build_s']=cost['reference_bank_build_s']
    z['total_s']=z.online_s+z.build_s+z.prefix_build_s+z.reference_build_s
    z['track']=np.where(z.method.isin(RANK),'A','B')
    save('settings',z);save('attempts',attempt);save('numerical',val);save('mask',soft);save('credit_checks',attr)
    return z
def summaries(z):
    main=z[z.phase=='main'];fresh=z[z.phase=='fresh'];summ=main.groupby(['dataset','track','method','d','k'])[MET].mean().reset_index()
    counts=main.groupby(['dataset','method','d','k']).agg(links=('query','nunique'),settings=('method','size')).reset_index()
    summ=summ.merge(counts);summ['status']=np.where(summ.settings==np.where(summ.dataset=='wiki',48,16),'FULL','PARTIAL')
    for ds in ['wiki','reddit']:
        for track in ['A','B']:
            a=summ[(summ.dataset==ds)&(summ.track==track)].copy()
            rows=[dict(dataset=ds,track=track,method=m,d=d,k=k,links=0,settings=0,status='INFEASIBLE') for m in (RANK if track=='A' else SEARCH) for d in [576,1152] for k in [4,8,16,32] if not ((a.method==m)&(a.d==d)&(a.k==k)).any()]
            save(f'{ds}_table_{track}',pd.concat([a,pd.DataFrame(rows)],ignore_index=True).sort_values(['method','d','k']))
    def mean(v):return v.groupby(['dataset','method']).agg(**{m:(m,'mean') for m in MET},settings=('d','size'),links=('query','nunique')).reset_index()
    overall=mean(main);save('pooled',overall);save('fresh_summary',mean(fresh))
    cc=[];ll=[]
    for ds,group in main.groupby('dataset'):
        for m in RANK+SEARCH:
            v=group[group.method==m];expect=384 if ds=='wiki' else 128
            for cap in [16,32,64,128,512,2048,0]:
                w=v[v.worlds<=cap] if cap else v
                ll.append(dict(dataset=ds,method=m,ceiling=cap or 'extended',status='FULL' if len(w)==expect else 'PARTIAL' if len(w) else 'INFEASIBLE',links=w['query'].nunique(),settings=len(w),expected=expect,**w[MET].mean().to_dict()))
            stat='FULL' if len(v)==expect else 'PARTIAL' if len(v) else 'INFEASIBLE'
            cc.append(dict(dataset=ds,method=m,status=stat,links=v['query'].nunique(),settings=len(v),expected=expect,widths=','.join(map(str,sorted(v.d.unique()))),budgets=','.join(map(str,sorted(v.k.unique())))))
        vv=overall[overall.dataset==ds].copy();vv['track']=np.where(vv.method.isin(RANK),'A','B');vv['full']=vv.settings.eq(384 if ds=='wiki' else 128)
        # Pareto layers within track and complete paired coverage. Fields kept separate.
        vv['frontier_rank']=np.nan
        for track in ['A','B']:
            ids=list(vv.index[(vv.track==track)&vv.full]);layer=1
            while ids:
                a=vv.loc[ids,['panel','unseen','total_s']].to_numpy()
                eff=[i for i,v in enumerate(a) if not ((a<=v).all(1)&(a<v).any(1)).any()]
                vv.loc[[ids[i] for i in eff],'frontier_rank']=layer;ids=[v for i,v in enumerate(ids) if i not in eff];layer+=1
        cf=[f for f in [T/'isolated_clocks.csv',T/'extra_isolated_clocks.csv'] if f.exists()]
        if cf:
            cold=pd.concat([pd.read_csv(f) for f in cf])
            cold=cold[(cold['repeat']==0)&(cold.dataset==ds)][['method','d','k','process_to_first_s','peak_kib']].rename(columns={'d':'cold_example_d','k':'cold_example_k','peak_kib':'cold_example_peak_kib'})
            vv=vv.merge(cold,on='method',how='left')
        save(ds+'_table_C',vv)
    save('completion',cc);save('regimes',ll)
    lev=main.assign(ceiling=main.worlds.map(lambda n:next((k for k in [16,32,64,128,512,2048] if n<=k),999999)))
    save('regimes_by_width_budget',lev.groupby(['dataset','method','ceiling','d','k']).agg(settings=('panel','size'),links=('query','nunique'),**{m:(m,'mean') for m in MET}).reset_index())
def paired(z):
    main=z[z.phase=='main'];p6=main[main.method=='P6'];rr=[]
    for ds,part in main.groupby('dataset'):
        for m,v in part.groupby('method'):
            if m=='P6':continue
            join=p6.merge(v,on=KEY,suffixes=('_p','_b'))
            for dim,gg in [('pooled',join),('576',join[join.d==576]),('1152',join[join.d==1152])]:
                if len(gg)==0:continue
                for metric in ['panel','unseen','tail','suppression','total_s']:
                    gg=gg.assign(diff=gg[metric+'_p']-gg[metric+'_b'])
                    u=gg.groupby('query').agg(diff=('diff','mean'),scale=('y_p',lambda v:np.abs(v).mean())).sort_index()
                    x=u['diff'].to_numpy();rng=np.random.default_rng(6199);n=len(x);boot=x[rng.integers(n,size=(12000,n))].mean(1)
                    ids=sorted(part['query'].unique());groups=pd.Series([ids.index(q)//4 for q in u.index],index=u.index)
                    groups=u['diff'].groupby(groups);blocks=groups.sum().to_numpy();sizes=groups.count().to_numpy();ii=rng.integers(len(blocks),size=(12000,len(blocks)));bb=blocks[ii].sum(1)/sizes[ii].sum(1)
                    low,high=np.quantile(boot,[.025,.975]);bl,bh=np.quantile(bb,[.025,.975]);cl,ch=np.quantile(boot,[.0125,.9875])
                    full=len(gg)==(384 if ds=='wiki' else 128)/(1 if dim=='pooled' else 2)
                    sign=-1 if metric=='suppression' else 1;delta=sign*x.mean()
                    bounds=[sign*v for v in ([cl,ch] if m=='wrap_author8' and metric=='panel' and dim=='pooled' else [low,high])]
                    practical=0.001 if metric!='total_s' else 0
                    status='Supported win' if max(bounds)<0 and delta<=-practical else 'Supported loss' if min(bounds)>0 and delta>=practical else 'Descriptive win only' if delta<0 else 'Competitive or inconclusive'
                    if not full:status='Not comparable'
                    rr.append(dict(dataset=ds,method=m,metric=metric,width=dim,full=full,links=n,settings=len(gg),p6=gg[metric+'_p'].mean(),baseline=gg[metric+'_b'].mean(),difference=x.mean(),median=np.median(x),win_pct=100*np.mean(sign*x<0),lo95=low,hi95=high,lo975=cl,hi975=ch,block_lo=bl,block_hi=bh,relative_to_logit=x.mean()/u.scale.mean(),status=status))
    df=pd.DataFrame(rr);save('paired',df)
    for ds in ['wiki','reddit']:
        a=df[(df.dataset==ds)&(df.width=='pooled')].copy()
        blank=[dict(dataset=ds,method=m,metric=metric,status='Not completed') for m in SEARCH+RANK if m!='P6' and m not in set(a.method) for metric in ['panel','unseen','suppression','total_s','tail']]
        save(ds+'_table_E',pd.concat([a,pd.DataFrame(blank)],ignore_index=True))
if __name__=='__main__':
    z=load();summaries(z);paired(z)
