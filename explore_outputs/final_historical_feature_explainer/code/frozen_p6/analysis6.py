from bench6 import *
from itertools import combinations
from explainer6 import TemporalFeatureExplainerP6
def interval(x):
    x=np.asarray(x);rng=np.random.default_rng(61071);n=len(x)
    ci=np.quantile(x[rng.integers(n,size=(12000,n))].mean(1),[.025,.975])
    groups=np.array([a.mean() for a in np.array_split(x,np.ceil(n/4).astype(int))])
    block=np.quantile(groups[rng.integers(len(groups),size=(12000,len(groups)))].mean(1),[.025,.975])
    return dict(n=n,diff=x.mean(),median=x.size and np.median(x),lo=ci[0],hi=ci[1],block_lo=block[0],block_hi=block[1],lower=(x<0).mean())
def contrasts(z):
    key=['query','d','k','seed'];out=[]
    for ds,roster in z.groupby('dataset'):
        aa=roster[roster.method=='P6'].set_index(key)
        for m,g in roster.groupby('method'):
            if m=='P6':continue
            bb=g.set_index(key);a=aa.loc[bb.index]
            for label,cond in [('all',np.ones(len(a),bool)),('576',a.index.get_level_values('d')==576),('1152',a.index.get_level_values('d')==1152),('equal_world_back',(a.worlds==bb.worlds)&(a.back==bb.back)),('equal_rows',(a.worlds==bb.worlds)&(a.back==bb.back)&(a.grad_rows==bb.grad_rows))]:
                if not np.sum(cond):continue
                x=a.loc[cond];y=bb.loc[cond]
                for metric in ['panel','unseen','tail','suppression','end_s','worlds','back','grad_rows']:
                    diff=(x[metric]-y[metric]).groupby('query').mean().sort_index();out.append(dict(dataset=ds,method=m,comparison=label,metric=metric,cases=len(x),p6=x[metric].mean(),baseline=y[metric].mean(),**interval(diff)))
    return out
def final_exact():
    init();out=[]
    for f in sorted((ROOT/'tables').glob('exact_*.json')):
        ds,q=f.stem.split('_')[1:];q=int(q);r=next(r for r in get('locks/cohorts.json') if r['dataset']==ds and r['query']==q);z=get(f);g=game(r,11 if ds=='wiki' else 0,8,dict(events=z['events'],cols=z['cols']))
        for v in z['games']:
            ss=canonical_set(solve(g,v['k'],Policy(**get('locks/final.json')['policy']))[0]);loss=abs(np.array(v['keep'])-v['y']).mean(1);ix=v['sets'].index(list(ss));out.append(dict(dataset=ds,query=q,k=v['k'],opt=loss.min(),p6=loss[ix],regret=loss[ix]-loss.min(),range=loss.max()-loss.min(),selected=ss))
    table('exact_final.csv',out)
def allocation():
    v=pd.read_csv(ROOT/'tables/budget.csv');d=data('dev');rows=[]
    for (ds,k),z in v[v.method=='ordinary'].groupby(['dataset','k']):
        init=d.query('dataset==@ds and k==@k and d==1152 and method=="A_signed"').set_index('query').initial
        for i,pair in enumerate(np.array_split(np.sort(z['query'].unique()),2)):
            hi=int(init.loc[pair].idxmax())
            scores=[]
            for mode in ['fixed','adaptive']:
                selected=[]
                for q in pair:
                    cap=32 if mode=='fixed' else 48 if q==hi else 16;selected.append(z[(z['query']==q)&(z.cap==cap)].iloc[0])
                x=pd.DataFrame(selected);rows.append(dict(dataset=ds,k=k,pair=i,method=mode,worlds=x.worlds.sum(),back=x.back.sum(),panel=x.panel.mean(),unseen=x.unseen.mean(),seconds=x.seconds.sum()))
    table('allocation.csv',rows)
def main():
    stages=['dev','select','combine','refine','prune','test'];stages+=sorted(x.name for x in (ROOT/'runs').glob('prune[0-9]*'))
    census=pd.read_csv(ROOT/'tables/census.csv');oldc=pd.read_csv(P5/'tables/census.csv');census=pd.concat([census,oldc[oldc.split!='test']]).drop_duplicates(['dataset','query']);tim=get('tables/enrollment_timing.json')
    overhead=(tim[2]['since_start']-tim[1]['since_start'])/len(get('locks/cohorts.json'))
    ds=[]
    for phase in stages:
        df=data(phase);df=df.merge(census[['dataset','query','build_s']],on=['dataset','query'])
        df['end_s']=df.total_s+df.build_s+overhead;ds.append(df)
    z=pd.concat(ds);table('all.csv',z)
    metrics='panel worst unseen tail suppression absolute initial worlds back grad_rows selection_s verify_s end_s peak_kib'.split()
    table('summary.csv',z.groupby(['stage','dataset','method'],as_index=False)[metrics].mean())
    test=z[z.stage=='test'];table('width.csv',test.groupby(['dataset','d','method'],as_index=False)[metrics].mean())
    table('by_k.csv',test.groupby(['dataset','d','k','method'],as_index=False)[metrics].mean())
    table('seed.csv',test.groupby(['dataset','seed','d','method'],as_index=False)[metrics].mean())
    table('pairs.csv',contrasts(test))
    cost=data('cost').merge(census[['dataset','query','build_s']]);cost['end_s']=cost.total_s+cost.build_s+overhead
    core=test.merge(cost[['dataset','query','seed','d']].drop_duplicates())
    table('sota.csv',pd.concat([cost,core]).groupby(['dataset','d','method'],as_index=False)[['k','panel','unseen','tail','suppression','end_s','worlds','grad_rows','back']].mean())
    table('capacity.csv',[dict(dataset=f.parent.name.split('_')[0],query=int(f.parent.name.split('_')[1]),d=int(f.parent.name.split('_')[-1]),**v) for f in (ROOT/'runs/cost').glob('*/capacity.json') for v in get(f)])
    records=[];stability=[];examples={}
    for folder in sorted((ROOT/'runs').glob('*/*')):
        if not (folder/'metrics.csv').exists():continue
        stage=folder.parent.name;ds,q,sd,width=folder.name.split('_');q,sd,width=int(q),int(sd),int(width)
        a=np.load(folder/'native.npz');rows=pd.read_csv(folder/'metrics.csv');ss=get(folder/'selections.json')
        for row in rows.itertuples():
            ids=ss[row.tag];assert len(set(ids))==len(ids)==row.k and min(ids)>=0 and max(ids)<width
            assert abs(abs(a['keep'][row.index,:3]-a['y']).mean()-row.panel)<1e-8
        if stage=='cost':continue
        tr=get(folder/'trace.json')
        for row in rows.itertuples():
            t=tr[row.tag]['steps'];best=np.inf
            for i,step in enumerate(t):
                value=step.get('keep',step.get('retained'))
                if value is None:continue
                loss=abs(np.asarray(value)-a['y']).mean();new=loss<best-1e-12;best=min(loss,best)
                records.append(dict(stage=stage,dataset=ds,query=q,seed=sd,d=width,k=row.k,method=row.method,round=step['stage'],kind=step['kind'],incumbent=best,improved=new,loss=loss,ratio=step.get('ratio'),refreshed=step.get('refreshed',False)))
        if stage!='test':continue
        if ds=='wiki' and sd!=11:
            other=get(ROOT/f'runs/test/wiki_{q}_11_{width}/selections.json')
            for tag,idx in ss.items():
                j=len(set(idx)&set(other[tag]))/len(set(idx)|set(other[tag]))
                name,k=tag.split('.');stability.append(dict(query=q,seed=sd,d=width,k=int(k),method=name,jaccard=j))
    table('proposals.csv',records);table('seed_stability.csv',stability)
    structural=[]
    for r in get('locks/cohorts.json'):
        root=P5 if r['split']=='dev' else ROOT
        hist=pd.read_csv(root/f'census/{r["dataset"]}_{r["query"]}.csv.gz',usecols=['event','max_recurrent','min_recurrent','max_hop','age','affected_states']).set_index('event')
        for width in [72,288,576,1152]:
            events=pools()[r['dataset'],r['query']][str(width)]['events'];hh=hist.loc[events]
            structural.append(dict(dataset=r['dataset'],query=r['query'],d=width,depth=hh.max_recurrent.max(),hop=hh.max_hop.max(),peak_affected=hh.affected_states.max(),age=hh.age.mean()))
    table('structure.csv',structural)
    sig=pd.read_csv(ROOT/'tables/signal.csv').groupby(['dataset','query','d']).material.mean().reset_index()
    panel=test.merge(sig);panel['signal_stratum']=np.where(panel.material>=.5,'at least half','below half')
    table('signal_strata.csv',panel.groupby(['dataset','method','signal_stratum'],as_index=False)[['panel','unseen']].mean())
    met=test.query('d==1152 and k==8').pivot(index=['dataset','query','seed'],columns='method',values='panel')
    for ds in DS:
        diff=(met.P6-met.P2).loc[ds]
        for lab,(q,seed) in [('gain',diff.idxmin()),('loss',diff.idxmax())]:
            out=TemporalFeatureExplainerP6(ds,int(seed),8,1152).explain(int(q));assert np.isclose(out['retention_results']['panel_mean'],met.loc[(ds,q,seed),'P6'],atol=2e-5)
            put(f'examples/{ds}_{lab}.json',out)
    allocation();final_exact()
    node('G7','COMPLETE','Native confirmation finished on 16 fresh links per dataset, four frozen checkpoints and 512 P6 selections. All returned addresses and measured panel errors passed package checks.', ['tables/pairs.csv','tables/sota.csv','tables/fresh_native.csv','runs/test'])
if __name__=='__main__':main()
