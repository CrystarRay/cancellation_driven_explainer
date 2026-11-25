from base5 import *
from enroll5 import pools
from case5 import explain
from scipy.stats import spearmanr
MET='panel worst unseen tail suppression absolute worlds back grad_rows attr_s select_s verify_s warm_s end_s peak_kib selected_events native_gradient_s'.split()
def readruns(ph):
    return pd.concat([pd.read_csv(f).assign(phase=ph,folder=str(f.parent.relative_to(OUT))) for f in sorted((OUT/'runs'/ph).glob('*/metrics.csv'))],ignore_index=True)
def boot(vals):
    x=np.array(vals,float);n=len(x)
    if n<2:return np.nan,np.nan
    rng=np.random.default_rng(150551);return np.quantile(rng.choice(x,(12000,n),replace=True).mean(1),[.025,.975])
def interval(x):
    x=np.asarray(x);blocks=[v.mean() for v in np.array_split(x,max(1,len(x)//4))]
    lo,hi=boot(x);bl,bh=boot(blocks)
    return dict(n=len(x),diff=x.mean(),median_diff=np.median(x),lo=lo,hi=hi,block_lo=bl,block_hi=bh,lower=np.mean(x<0))
def comparisons(d,regime):
    keys=['dataset','query','seed','k','d'];p4=d[d.method=='P4'].set_index(keys);out=[]
    for (ds,m),z in d[d.method!='P4'].groupby(['dataset','method']):
        left=p4.loc[z.set_index(keys).index];right=z.set_index(keys).loc[left.index]
        for metric in ['panel','unseen','tail','suppression','worlds','back','warm_s','end_s']:
            a=left[metric];b=right[metric];x=(a-b).groupby('query').mean().sort_index()
            out.append(dict(dataset=ds,method=m,regime=regime,metric=metric,p4=a.mean(),other=b.mean(),matched_cases=len(a),**interval(x)))
    return out
def analyze():
    phases=['dev','test','cost','direct','deep','enriched','relative']
    d=pd.concat([readruns(ph) for ph in phases],ignore_index=True)
    pc=pd.read_csv(OUT/'tables/construction.csv');shared=read('tables/shared_cost.json')
    reference_s=shared['reference_bank_build_s']/len(read('QUERY_COHORTS.json'));cache={seed:x['build_seconds'] for seed,x in zip([11,29,47],shared['caches'])}
    d=d.merge(pc[['dataset','query','candidate_s']],on=['dataset','query'])
    d['reference_s']=reference_s;d['cache_build_s']=d.seed.map(cache).fillna(0)
    d['end_s']=d.total_s+d.candidate_s+reference_s
    d['cold_upper_s']=d.end_s+d.cache_build_s
    d['native_gradient_s']=d.reverse_s+np.where(d.method.isin(['gradient','ig','midpoint']),d.attr_s,0.)
    prim=d[d.phase=='test'];assert len(prim[prim.method=='P4'])==1920
    both=pd.concat([prim,d[d.phase=='cost']],ignore_index=True)
    tab('all_measurements.csv',d)
    for name,keys in [('scaling','dataset method d'),('per_seed','dataset method seed d'),('by_k','dataset method k d'),('by_query','dataset query method d')]:
        agg=both.groupby(keys.split());z=agg[MET].mean().reset_index();z['n_links']=agg['query'].nunique().to_numpy();z['cases']=agg.size().to_numpy();tab(name+'.csv',z)
    pairs=[]
    for label,group in [('large',both[both.d>=576]),('small',both[both.d<=144]),*[(str(w),both[both.d==w]) for w in WIDTH]]:pairs.extend(comparisons(group,label))
    tab('paired.csv',pairs)
    # Change in paired advantage between candidate-width regimes.
    out=[]
    for (ds,m),v in prim.groupby(['dataset','method']):
        if m not in ['P2','matched','gradient','ig']:continue
        other=prim[(prim.dataset==ds)&(prim.method=='P4')]
        for met in ['panel','unseen','end_s','warm_s']:
            def slope(z):return z[z.d>=576].groupby('query')[met].mean()-z[z.d<=144].groupby('query')[met].mean()
            out.append(dict(dataset=ds,method=m,metric=met,**interval(slope(other)-slope(v))))
    tab('scaling_interactions.csv',out)
    # Native factor decomposition and matched-compute budget envelope, on common cost-panel cases.
    exp=d[d.phase=='cost'];support=exp[['dataset','query','seed','d','k']].drop_duplicates();panel=both.merge(support,on=['dataset','query','seed','d','k'])
    frontier=[];targets=[];caps=[];latency=[];times=[.05,.1,.25,.5,1.,2.,5.,15.,60.]
    goals=read('locks/test.json')['target']
    for key,z in panel.groupby(['dataset','query','seed','d','k']):
        info=dict(zip(['dataset','query','seed','d','k'],key))
        values=z[['panel','unseen','end_s']].to_numpy()
        for i,(_,r) in enumerate(z.iterrows()):
            nd=not ((values<=values[i]).all(1)&(values<values[i]).any(1)).any()
            frontier.append(dict(**info,method=r.method,nondominated=nd,worlds=r.worlds,back=r.back,panel=r.panel,unseen=r.unseen,end_s=r.end_s))
        good=z[z.panel<=goals[key[0]]].sort_values('end_s')
        targets.append(dict(**info,target=goals[key[0]],method=good.iloc[0].method if len(good) else 'unattained',seconds=good.iloc[0].end_s if len(good) else np.nan))
        for cap in [8,16,32,64,128]:
            vv=z[z.worlds<=cap].sort_values('panel')
            if len(vv):caps.append(dict(**info,cap=cap,method=vv.iloc[0].method,panel=vv.iloc[0].panel,unseen=vv.iloc[0].unseen,back=vv.iloc[0].back,end_s=vv.iloc[0].end_s))
        for cap in times:
            vv=z[z.end_s<=cap].sort_values('panel')
            if len(vv):latency.append(dict(**info,seconds_cap=cap,method=vv.iloc[0].method,panel=vv.iloc[0].panel,unseen=vv.iloc[0].unseen))
    tab('frontier.csv',frontier);tab('world_envelope.csv',caps);tab('runtime_envelope.csv',latency);tab('time_to_target.csv',targets)
    tab('target_attainment.csv',both.assign(attain=both.panel<=both.dataset.map(goals)).groupby(['dataset','d','method'],as_index=False).agg(attainment=('attain','mean'),mean_end_s=('end_s','mean'),links=('query','nunique')))
    tab('diagnostics.csv',d[d.phase.isin(['deep','direct','enriched','relative'])].groupby(['phase','dataset','method','d','k'],as_index=False)[MET].mean())
    fields=[];paths=[];capacity=[];permutation=[];stability=[];selection_depth=[]
    for folder in sorted((OUT/'runs').glob('*/*')):
        if not (folder/'metrics.csv').exists():continue
        ds,sq,ss,dd=folder.name.split('_');q,seed,width=map(int,(sq,ss,dd));phase=folder.parent.name
        z=pd.read_csv(folder/'metrics.csv');a=np.load(folder/'native.npz');assert np.isfinite(a['keep']).all() and np.isfinite(a['remove']).all()
        selections=read(folder/'selections.json');code=np.load(folder/'credits.npz')
        for r in z.itertuples():
            i=r.index;mask=a['masks'][i];ind=np.flatnonzero(mask)
            assert set(selections[r.tag])==set(ind) and sum(mask)==r.k and len(ind)==len(selections[r.tag])
            assert abs(abs(a['y']-a['keep'][i,:3]).mean()-r.panel)<1e-9 and len(code[r.tag]) in (0,width)
        if phase=='cost':
            for v in read(folder/'capacity.json'):capacity.append(dict(dataset=ds,query=q,d=width,**v))
            a1=np.load(folder/'permutations.npz')
            for key in a1:
                v=a1[key];permutation.append(dict(dataset=ds,query=q,d=width,ri=key,l1=np.abs(v[0]-v[1]).sum(),mean_norm=np.abs(v).sum(1).mean(),completeness=abs(v.sum(1)[0]-v.sum(1)[1])))
        if phase!='test':continue
        meta=eventframe(ds,q)
        selected_meta=meta.loc[a['events']]
        fields.append(dict(dataset=ds,query=q,seed=seed,d=width,events=len(a['events']),max_depth=selected_meta.max_recurrent.max(),max_min_depth=selected_meta.min_recurrent.max(),max_hop=selected_meta.max_hop.max(),max_states=selected_meta.affected_states.max(),sum_states=selected_meta.affected_states.sum(),age=selected_meta.age.mean(),direct_slots=selected_meta.appearances.sum(),raw_distance=np.mean(np.linalg.norm(a['refs'][25:,a['cols']]-a['x'][a['cols']],axis=1)),unique_masks=len(a['masks'])))
        for r in z[z.method.isin(['P4','P2','P3','gradient','matched'])].itertuples():
            inds=np.array(selections[r.tag]);es=a['events'][a['cols'][inds]//172];me=meta.loc[es]
            selection_depth.append(dict(dataset=ds,query=q,seed=seed,k=r.k,d=width,method=r.method,recurrent_only=np.mean(me.route=='recurrent'),mean_min_depth=me.min_recurrent.mean(),mean_max_depth=me.max_recurrent.mean(),mean_hop=me.min_hop.mean(),mean_age=me.age.mean()))
            if width==72:continue
            prev=list(WIDTH)[list(WIDTH).index(width)-1];old=pool_selections(ds,q,seed,prev);old_cols=pool_cols(ds,q,prev)
            oldmask=set(old_cols[j] for j in old[r.tag]);ms=set(a['cols'][inds]);stability.append(dict(dataset=ds,query=q,seed=seed,k=r.k,d=width,method=r.method,jaccard=len(ms&oldmask)/len(ms|oldmask)))
    tab('pool_structure.csv',fields);tab('stability.csv',stability);tab('selected_paths.csv',selection_depth);tab('solver_capacity.csv',capacity);tab('owen_convergence.csv',permutation)
    sig=pd.read_csv(OUT/'tables/independent_signal.csv');sig['material']=abs(sig.effect)>sig.dataset.map({'wiki':.0001,'reddit':.0005})
    zz=sig[sig.kind=='singleton'].groupby(['dataset','query','width'],as_index=False).material.mean().rename(columns={'width':'d'})
    strat=prim.merge(zz).assign(signal_group=lambda v:np.where(v.material>=.5,'at_least_half','below_half'))
    tab('signal_strata.csv',strat.groupby(['dataset','method','d','signal_group'],as_index=False).agg(panel=('panel','mean'),unseen=('unseen','mean'),links=('query','nunique')))
    meta=pd.DataFrame(fields);zz=prim.merge(meta,on=['dataset','query','seed','d']).query("method in ['P4','P2','matched']")
    zz['depth_group']=np.where(zz.dataset=='wiki',np.where(zz.max_min_depth<=3,'0–3',np.where(zz.max_min_depth<=8,'4–8','9+')),np.where(zz.max_hop==2,'2-hop','1-hop'))
    tab('depth_strata.csv',zz.groupby(['dataset','method','depth_group','d'],as_index=False).agg(panel=('panel','mean'),unseen=('unseen','mean'),reverse_s=('native_gradient_s','mean'),links=('query','nunique')))
    # H5 contrast on confirmation pools with at least two material audit cells in the width increment.
    tab('signal_paired.csv',comparisons(strat[(strat.d>=576)&(strat.material>=.5)],'active_large'))
    pop=pd.read_csv(OUT/'tables/population_signal.csv');pop['material']=abs(pop.effect)>pop.dataset.map({'wiki':.0001,'reddit':.0005});pop['estimate']=pop.weight*pop.material
    tab('population_estimates.csv',pop.groupby(['dataset','query'],as_index=False).agg(estimated_material_coordinates=('estimate','sum'),reachable_coordinates=('weight','sum'),sampled_cells=('coordinate','size')))
    (OUT/'examples').mkdir(exist_ok=True);v=prim[(prim.d==1152)&(prim.k==8)].pivot(index=['dataset','query','seed'],columns='method',values='panel')
    for ds in DS:
        e=v.loc[ds];diff=e.P4-e.P2
        for name,(q,sd) in [('gain',diff.idxmin()),('loss',diff.idxmax())]:save(f'examples/{ds}_{name}.json',explain(ds,int(q),int(sd),1152,8))
    for n,res in [('A','Five nested widths qualified at all four feature budgets.'),('B','Native path/depth census, selected paths and separate structural and signal-enriched games evaluated.'),('C','Author solver, capped hierarchical estimates, greedy, native gradient and attribution wrappers measured with explicit acquisition costs.'),('D','World and latency frontiers evaluated on identical cost-panel cases.'),('E','Strict unseen replacement, signal strata, chronology and seed analyses completed.'),('F','Native preparation, backward, candidate search, verification, shared cache and independent cold runs recorded.'),('G2','All 1920 primary P4 cases verified with native keep and remove alongside paired competitors.')]:state(n,res)
@lru_cache(4)
def eventframe(ds,q):return pd.read_csv(OUT/f'census/{ds}_{q}.csv.gz',dtype={'paths':str}).set_index('event')
@lru_cache(12)
def pool_selections(ds,q,seed,d):return read(f'runs/test/{ds}_{q}_{seed}_{d}/selections.json')
@lru_cache(8)
def pool_cols(ds,q,d):return pools()[ds,q][str(d)]['cols']
if __name__=='__main__':analyze()
