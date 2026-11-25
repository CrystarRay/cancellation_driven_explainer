from analyze5 import *
def main():
    z=pd.read_csv(OUT/'tables/all_measurements.csv');rr=read('QUERY_COHORTS.json');summary=[];sur=[];cens=[];layer=[];enr=[]
    for r in rr:
        ds,q=r['dataset'],r['query'];m=eventframe(ds,q).reset_index()
        m['min_depth']=np.where(m.appearances>0,0,m.min_recurrent) if ds=='wiki' else m.min_hop
        m['log_paths']=np.log10(np.asarray(m.paths,float))
        for name,g in m.groupby('route'):
            cens.append(dict(dataset=ds,query=q,split=r['split'],route=name,events=len(g),feasible=int((g.affected_states<=48).sum()),mean_age=g.age.mean(),age_p90=g.age.quantile(.9),mean_affected=g.affected_states.mean(),p90_affected=g.affected_states.quantile(.9),max_affected=g.affected_states.max(),log10_paths_p90=g.log_paths.quantile(.9),max_state_fanout=g.state_fanout.max()))
        for field in (['min_recurrent','max_recurrent'] if ds=='wiki' else ['min_hop','max_hop']):
            bins=[-1,0,3,8,16,48,128,256,10000] if ds=='wiki' else [-1,1,2]
            for it,n in pd.cut(m[field],bins).value_counts(sort=False).items():layer.append(dict(dataset=ds,query=q,split=r['split'],field=field,low=it.left,high=it.right,count=n))
        if r['split']=='dev':
            f=next((OUT/'runs/enriched').glob(f'{ds}_{q}_*/native.npz'));a=np.load(f)
            es=a['events'];v=pd.read_csv(OUT/'tables/signal.csv');v=v[(v.dataset==ds)&(v['query']==q)&v.event.isin(es)&(v.kind=='whole_event')]
            for row in v.itertuples():enr.append(dict(dataset=ds,query=q,event=row.event,screen_effect=row.effect,route=row.route,depth=row.depth))
        if r['split']!='test':continue
        for seed in ([11,29,47] if ds=='wiki' else [0]):
            for d in WIDTH:
                f=OUT/f'runs/test/{ds}_{q}_{seed}_{d}'
                traces=read(f/'trace.json');data=pd.read_csv(f/'metrics.csv')
                for k in K:
                    for method in ['P4','matched']:
                        t=traces[f'{method}.{k}'];start=min(v['error'] for v in t if v['stage']==0)
                        fin=min(v['error'] for v in t);v=[u for u in t if u['stage']>0]
                        sur.append(dict(dataset=ds,query=q,seed=seed,d=d,k=k,method=method,start=start,final=fin,improvement=start-fin,forecast_error=np.mean([u['forecast_error'] for u in v]) if v else np.nan,improved=fin<start-1e-10))
    tab('enrichment_selection.csv',enr);tab('census_routes.csv',cens);tab('census_depth.csv',layer);tab('surrogate.csv',sur)
    zz=z[z.phase=='test'];keys=['dataset','query','seed','d','k']
    a=zz[zz.method=='P4'].set_index(keys);b0=zz[zz.method=='matched'].set_index(keys)
    ok=(a.worlds==b0.worlds)&(a.back==b0.back)
    for ds in DS:
        for w in WIDTH:
            g=a[(a.index.get_level_values('dataset')==ds)&(a.index.get_level_values('d')==w)]
            good=ok.loc[g.index];x=g[good]
            for col in ['panel','unseen','end_s']:
                y=(x[col]-b0.loc[x.index,col]).groupby('query').mean()
                summary.append(dict(dataset=ds,d=w,metric=col,total=len(g),same_cost=len(x),**interval(y)))
    tab('same_cost.csv',summary)
    # Check the reverse descendant union and min/max path on the qualification cohort independently.
    init();checks=[]
    for r in rr:
        if r['split']!='qual' or r['dataset']!='wiki':continue
        q=r['query'];es=pools()['wiki',q]['1152']['events'];old=c.c3.checks.depth(dict(r,events=es));g=eventframe('wiki',q)
        for v in old:
            e=v['event'];actual=p.native.cone(q,(e,))[-1];assert actual==g.loc[e,'affected_states'] and v['max_depth']==g.loc[e,'max_recurrent']
            checks.append(dict(query=q,event=e,active_states=actual,max_depth=v['max_depth']))
    tab('census_parity.csv',checks)
if __name__=='__main__':main()
