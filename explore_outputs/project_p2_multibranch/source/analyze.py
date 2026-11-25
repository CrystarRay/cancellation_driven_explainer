from controller import *
def table(name,df):df.to_csv(ROOT/f'tables/{name}.csv',index=False)
def interval(v):
    a=np.asarray(v);rng=np.random.default_rng(8242)
    return np.quantile(a[rng.integers(len(a),size=(10000,len(a)))].mean(1),[.025,.975])
def main():
    parts=[results(p) for p in ('dev','refine','combine','prune','test')];d=pd.concat(parts,ignore_index=True)
    table('all_metrics',d);z=d[d.phase=='test'].copy()
    assert z[['dataset','query','seed']].drop_duplicates().shape[0]==68
    n=z.groupby(['dataset','seed','query','k']).method.nunique();assert n.nunique()==1
    assert sha(ROOT/'locks/queries.json')==load('locks/freeze.json')['query_hash']
    cols=['in_mean','in_worst','out_mean','out_worst','tail90','suppression','minsup','absolute','signed_logit','feasible','out_suppression','selection_worlds','verification_worlds','backwards','differentiated','seconds','verify_s','setup','rss_kib']
    z['total_warm']=z.seconds+z.verify_s;cols.append('total_warm')
    for name,grp in [('test_summary',['method','dataset']),('test_by_k',['method','dataset','k']),('test_by_seed',['method','dataset','seed']),('test_by_query',['method','dataset','query'])]:
        a=z.groupby(grp)[cols].mean().reset_index();a['degradation_ratio']=a.out_mean/a.in_mean.clip(lower=1e-9);table(name,a)
    pairs=[];front=[]
    for ds,df in z.groupby('dataset'):
        for metric in ['in_worst','out_mean','out_worst','minsup','suppression','feasible','selection_worlds','total_warm']:
            piv=df.groupby(['query','method'])[metric].mean().unstack().sort_index()
            for m in piv:
                v=piv[m]-piv['final'] if metric not in ('minsup','suppression','feasible') else piv['final']-piv[m]
                lo,hi=interval(v);lb,hb=interval(v.to_numpy().reshape(-1,2).mean(1))
                pairs.append(dict(dataset=ds,metric=metric,comparator=m,n=len(v),gain=v.mean(),median=v.median(),low=lo,high=hi,block_low=lb,block_high=hb,wins=sum(v>1e-12),losses=sum(v< -1e-12),ties=sum(abs(v)<=1e-12)))
        for k in [0,*BUDGETS]:
            a=(df if not k else df[df.k==k]).groupby('method')[['in_worst','out_mean','minsup','total_warm']].mean();a.minsup*=-1
            for m,val in a.iterrows():
                dominated=a[(a<=val).all(axis=1)&(a<val).any(axis=1)].index.tolist()
                front.append(dict(dataset=ds,k=k,method=m,nondominated=not dominated,dominators=' '.join(dominated)))
    table('paired_intervals',pd.DataFrame(pairs));table('pareto',pd.DataFrame(front))
    selections=[];probes=[];refs=[];qualification=[];candfront=[];discrete=[]
    for ph in ['dev','refine','combine','prune','test']:
        for p in sorted((ROOT/'runs'/ph).glob('*/metrics.csv')):
            folder=p.parent;df=pd.read_csv(p);rec=df.iloc[0]
            lock=load(folder/'selections.json');traj=load(folder/'trajectory.json');qual=load(folder/'qualification.json')
            qualification.append(dict(dataset=rec.dataset,query=rec['query'],seed=rec.seed,phase=ph,**qual))
            with np.load(folder/'native.npz') as a,np.load(folder/'attributions.npz') as values:
                x=a['x'];cols0=a['cols'];r=a['refs'];dy=float(a['y'])
                selected=a['masks'];keep=a['keep'];remove=a['remove']
                for j in [0,1,2,*range(25,33)]:
                    refs.append(dict(dataset=rec.dataset,query=rec['query'],phase=ph,seed=rec.seed,bank_index=j,donor=a['ref_ids'][j],distance=np.linalg.norm((x-r[j])[cols0]),nearest_fit=np.min(np.linalg.norm(r[:25,cols0]-r[j,cols0],axis=1))))
                for row in df.itertuples():
                    tag=f'{row.method}.{row.k}';s=lock[tag];mask=selected[row.mask_index];assert sorted(s)==list(np.where(mask)[0]) and row.k==sum(mask)
                    assert abs(max(abs(keep[row.mask_index,:3]-dy))-row.in_worst)<1e-8
                    if ph=='test' and row.method=='final':
                        for i in s:
                            j=int(cols0[i]);selections.append(dict(dataset=rec.dataset,query=rec['query'],seed=rec.seed,k=row.k,event=a['events'][j//172],column=j%172,factual=x[j],reference=r[0,j],contribution=values[tag][i],singleton=values[f'ablation.{row.k}'][i]))
                    tr=traj[tag]
                    if 'mask' in tr['details']:
                        details=tr['details']['mask'];discrete.append(dict(dataset=rec.dataset,query=rec['query'],phase=ph,method=row.method,k=row.k,relaxed=details['final_soft'],rounded=row.in_worst))
                    logs=tr['trace']
                    if not logs or not isinstance(logs[0],dict) or 'retained' not in logs[0]:continue
                    for l,v in enumerate(logs):
                        q=dict(dataset=rec.dataset,query=rec['query'],seed=rec.seed,phase=ph,method=row.method,k=row.k,step=l+1,stage=v['stage'],kind=v['kind'],accepted=v['improved'],final=set(v['mask'])==set(s),error=max(abs(dy-np.array(v['retained']))))
                        probes.append(q)
                        if ph=='dev' and row.method.startswith('A_'):
                            front2=[(max(abs(dy-np.array(b['retained']))),-b['suppression']) for b in logs[:l+1]]
                            a2=np.array(front2);survive=[j for j,vv in enumerate(a2) if not np.any((a2<=vv).all(1)&(a2<vv).any(1))]
                            candfront.append(dict(**q,nondominated_steps=json.dumps(survive)))
    for n,vals in [('addresses',selections),('probes',probes),('reference_distances',refs),('numerics',qualification),('candidate_pareto',candfront),('continuous_discrete',discrete)]:table(n,pd.DataFrame(vals))
    t=pd.DataFrame(selections);table('signed_accuracy',t.groupby('dataset').apply(lambda g:pd.Series(dict(mae=(g.singleton-g.contribution).abs().mean(),material=sum(g.singleton.abs()>1e-7),sign_agreement=(np.sign(g[g.singleton.abs()>1e-7].singleton)==np.sign(g[g.singleton.abs()>1e-7].contribution)).mean())),include_groups=False).reset_index())
if __name__=='__main__':main()
