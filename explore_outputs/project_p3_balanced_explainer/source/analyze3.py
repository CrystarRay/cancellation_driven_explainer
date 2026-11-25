from control3 import *
from collections import Counter
def boot(a):
    a=np.asarray(a);rng=np.random.default_rng(2281)
    return np.quantile(rng.choice(a,(10000,len(a))).mean(1),[.025,.975])
def main():
    freeze=read('locks/freeze.json')
    assert all(digest(OUT/'source'/k)==v for k,v in freeze['code'].items()) and digest(OUT/'PROTOCOL.md')==freeze['protocol']
    phases=['dev','tournament','combine','refine','prune','test','wide']
    frames={ph:frame(ph) for ph in phases};df=frames['test'].copy()
    assert df.groupby(['dataset','seed','query','k']).ngroups==224 and df.groupby(['dataset','seed','query','k']).method.nunique().nunique()==1
    df['warm_s']=df.seconds+df.verify_s;df['total_s']=df.warm_s+df.setup
    cols=['in_mean','in_worst','out_mean','out_tail','out_worst','suppression','minimum','attain','absolute','out_suppression','worlds','backwards','gradworlds','verify','warm_s','total_s','rss','seconds','setup','verify_s']
    table('all_observations',pd.concat(frames.values(),ignore_index=True))
    for name,grp in [('summary',['dataset','method']),('by_k',['dataset','method','k']),('by_seed',['dataset','method','seed']),('by_query',['dataset','method','query'])]:
        table('test_'+name,df.groupby(grp)[cols].mean().reset_index())
    summary('wide')
    deltas=[];front=[];deadline=[];refs=[];features=[];proposals=[];near=[];actual=[]
    for ds,part in df.groupby('dataset'):
        for col in ['in_mean','in_worst','out_mean','out_tail','suppression','attain','absolute','worlds','backwards','warm_s']:
            piv=part.groupby(['query','method'])[col].mean().unstack().sort_index()
            for method in piv:
                if method=='P3':continue
                v=piv.P3-piv[method];lo,hi=boot(v);bl,bh=boot(v.to_numpy().reshape(-1,2).mean(1))
                deltas.append(dict(dataset=ds,comparator=method,metric=col,n=len(v),delta=v.mean(),median=v.median(),lo=lo,hi=hi,adjacent_lo=bl,adjacent_hi=bh,positive=(v>1e-12).sum(),negative=(v< -1e-12).sum()))
        for k in [0,*K]:
            a=(part if k==0 else part[part.k==k]).groupby('method')[['out_mean','in_mean','attain','warm_s']].mean();a=a.drop(index='unpruned');a.attain*=-1
            for m,c in a.iterrows():
                dom=a[(a<=c).all(axis=1)&(a<c).any(axis=1)].index
                front.append(dict(dataset=ds,k=k,method=m,nondominated=len(dom)==0,dominators=' '.join(dom)))
        for m,v in part.groupby('method'):
            for sec in [.1,.25,1.]:
                on=v[v.warm_s<=sec];deadline.append(dict(dataset=ds,method=m,deadline=sec,coverage=len(on)/len(v),in_mean=on.in_mean.mean(),unseen=on.out_mean.mean(),attainment=on.attain.mean()))
        aa=part[part.method=='P3'].set_index(['query','k','seed']);bb=part[part.method=='matched_policy'].set_index(['query','k','seed']);ix=(aa.worlds==bb.worlds)&(aa.backwards==bb.backwards)
        for c in ['in_mean','out_mean','attain','suppression']:
            near.append(dict(dataset=ds,metric=c,matched=len(aa[ix]),total=len(ix),p3=aa.loc[ix,c].mean(),control=bb.loc[ix,c].mean()))
    for phase in phases:
        for f in sorted((OUT/'runs'/phase).glob('*/metrics.csv')):
            z=pd.read_csv(f);context=z.iloc[0];d=f.parent;a=np.load(d/'native.npz');tr=read(d/'traces.json')
            y=float(a['y']);masks=a['masks'];credit=np.load(d/'attribution.npz');sel=read(d/'selection.json')
            actual.append(dict(phase=phase,dataset=context.dataset,query=context['query'],seed=context.seed,unique_verified_masks=len(masks),native_verification_worlds=len(masks)*22))
            for j,rr in enumerate(a['refs']):
                r=rr[a['cols']];refs.append(dict(dataset=context.dataset,phase=phase,query=context['query'],seed=context.seed,idx=j,event=a['ids'][j],sha256=hashlib.sha256(r.tobytes()).hexdigest(),distance=np.linalg.norm(a['x'][a['cols']]-r),min_fit_distance=np.linalg.norm(a['refs'][:25,a['cols']]-r,axis=1).min()))
            for row in z.to_dict('records'):
                tag=f"{row['method']}.{row['k']}";m=masks[row['index']];assert np.array_equal(np.flatnonzero(m),np.sort(sel[tag])) and sum(m)==row['k']
                assert abs(abs(y-a['keep'][row['index'],:3]).mean()-row['in_mean'])<1e-9
                if phase=='test' and row['method']=='P3':
                    for ix in np.flatnonzero(m):
                        addr=a['cols'][ix]
                        features.append(dict(dataset=row['dataset'],query=row['query'],seed=row['seed'],k=row['k'],event=a['events'][addr//172],j=addr%172,x=a['x'][addr],reference=a['refs'][0,addr],credit=credit[tag][ix],singleton=credit[f"ablation.{row['k']}"][ix]))
                trace=tr[tag]['trace']
                if not trace or not isinstance(trace[0],dict) or 'proposal' not in trace[0]:continue
                for step,t in enumerate(trace):
                    proposals.append(dict(dataset=row['dataset'],phase=phase,method=row['method'],query=row['query'],seed=row['seed'],k=row['k'],step=step,stage=t['stage'],kind=t['proposal'],worlds=t['worlds'],retention=np.mean(abs(np.asarray(t['keep_logits'])-y)),suppression=np.min(np.sign(y)*(y-np.asarray(t['remove_logits']))),final=np.array_equal(np.sort(t['mask']),np.flatnonzero(m)),incumbent=t.get('incumbent',-1)))
    for n,rows in [('paired',deltas),('frontier',front),('runtime_caps',deadline),('reference_hashes',refs),('addresses',features),('probes',proposals),('realized_equal_compute',near),('verification_costs',actual)]:table(n,pd.DataFrame(rows))
    for ds in ['wiki','reddit']:
        ex=next((OUT/'examples').glob(ds+'_*.json'));v=read(ex);r=df[(df.dataset==ds)&(df['query']==v['query_id'])&(df.seed==v['seed'])&(df.method=='P3')&(df.k==8)].iloc[0]
        assert abs(r.in_mean-v['sufficiency']['in_mean'])<(1e-8 if ds=='wiki' else 1e-5)
    record('G6','ADVANCE','Balanced gains survive fresh chronological queries.','Verified all 224 primary query–seed–budget combinations across 28 fresh links. Wider scope reported separately.','scientific synthesis',cohort='locks/cohorts.json / test',baseline='tables/test_summary.csv',uncertainty='tables/paired.csv',numerics='tables/independent_mutable_*.json',cost='tables/verification_costs.csv')
if __name__=='__main__':main()
