"""Resource-regime tables, explanation stability and paired wrapper effects."""
from analyze_b import *
import hashlib
def main():
    v=pd.read_csv(T/'settings.csv');z=v[v.phase=='main'];reg=[];st=[];eff=[];er=[];kernel=[];ow=[];vv=[]
    save('checkpoint_fidelity',z.groupby(['dataset','seed','d','k','method'])[MET].mean().reset_index())
    save('per_query',z.groupby(['dataset','query','method']).agg(settings=('k','size'),**{m:(m,'mean') for m in MET}).reset_index())
    for folder in sorted((D/'runs/main').iterdir()):
        ds,q,seed,d=folder.name.split('_');q,seed,d=map(int,(q,seed,d))
        ix=(folder/'ig64/integration.json')
        if ix.exists():er.append(dict(dataset=ds,query=q,seed=seed,d=d,**read(ix)))
        for stage in ['core','medium','owen','paths','greedy','ig64']:
            f=folder/stage/'selections.json'
            if not f.exists():continue
            masks=read(f);n=folder/stage/'native.npz'
            if not n.exists():continue
            with np.load(n) as u:
                cols=u['cols'];ev=u['events'];nn=(u['refs'][0,cols]!=u['x'][cols]).sum()
                if stage=='owen':ow.append(dict(dataset=ds,query=q,seed=seed,d=d,changing_players=nn,events=len(ev)))
                for tag,ids in masks.items():
                    m,k=tag.split('.');vset=frozenset((int(ev[cols[i]//172]),int(cols[i]%172)) for i in ids)
                    st.append((ds,q,seed,d,int(k),m,vset))
        if (folder/'paths/paths.npz').exists():
            with np.load(folder/'paths/paths.npz') as u:
                a=u['0'];sd=a.std(0,ddof=1)/np.sqrt(len(a))
                eff.append(dict(dataset=ds,query=q,seed=seed,d=d,paths=len(a),mean_empirical_se=sd.mean(),max_empirical_se=sd.max(),top16_jaccard=jacc(a[0],a[1],16)))
    save('ig_completeness',er);save('owen_dimensions',ow);save('permutation_sampling_variance',eff)
    u=pd.DataFrame(st,columns=['dataset','query','seed','d','k','method','s'])
    wide=u.pivot(index=['dataset','query','seed','k','method'],columns='d',values='s').dropna()
    save('width_stability',[dict(zip(wide.index.names,i),overlap=len(a&b)/len(a|b)) for i,(a,b) in zip(wide.index,wide[[576,1152]].itertuples(index=False,name=None))])
    piv=u[u.dataset=='wiki'].pivot(index=['query','d','k','method'],columns='seed',values='s').dropna()
    save('seed_stability',[dict(zip(piv.index.names,i),jaccard=np.mean([len(a&b)/len(a|b),len(b&c)/len(b|c),len(a&c)/len(a|c)])) for i,(a,b,c) in zip(piv.index,piv[[11,29,47]].itertuples(index=False,name=None))])
    for f in T.glob('probes_*.npz'):
        _,ds,d=f.stem.split('_');d=int(d)
        with np.load(f) as a:
            for m,names in [('kernel160',['kernel160_58213','kernel160_58214']),('kernel512',['kernel512_58213','kernel512_58214']),('author8',['author8','repeat_author8'])]:
                if all(k in a for k in names):
                    a1,a2=[a[k] for k in names];kernel.append(dict(dataset=ds,d=d,method=m,mae=np.mean(abs(a1-a2)),relative_l1=np.sum(abs(a1-a2))/max(1e-15,np.sum(abs(a1))),top16_jaccard=jacc(a1,a2,16)))
    save('attribution_repeatability',kernel)
    for (ds,m),g in z.groupby(['dataset','method']):
        if not m.startswith('wrap_'):continue
        j=g.merge(z[z.method==m[5:]],on=KEY,suffixes=('_w','_r'))
        if not len(j):continue
        for metric in ['panel','unseen','suppression','worlds','online_s']:
            x=(j[metric+'_w']-j[metric+'_r']).groupby(j['query']).mean();rng=np.random.default_rng(6199);xx=rng.choice(x,(12000,len(x))).mean(1)
            vv.append(dict(dataset=ds,wrapped=m,metric=metric,links=len(x),settings=len(j),difference=x.mean(),lo=np.quantile(xx,.025),hi=np.quantile(xx,.975)))
    save('wrapper_increment',vv)
    for ds in ['wiki','reddit']:
        for m in RANK+SEARCH:
            for d in [576,1152]:
                for k in [4,8,16,32]:
                    subset=z[(z.dataset==ds)&(z.method==m)&(z.k==k)&(z.d==d)];exp=48 if ds=='wiki' else 16
                    for cap in [16,32,64,128,512,2048,0]:
                        a=subset[subset.worlds<=cap] if cap else subset
                        reg.append(dict(dataset=ds,method=m,ceiling=cap or 'extended',d=d,k=k,source_links=a['query'].nunique(),settings=len(a),status='FULL' if len(a)==exp else 'PARTIAL' if len(a) else 'INFEASIBLE',**a[MET].mean().to_dict()))
    save('regimes_by_width_budget',reg)
def jacc(a,b,k):
    x=set(np.argsort(-abs(a),kind='stable')[:k]);y=set(np.argsort(-abs(b),kind='stable')[:k]);return len(x&y)/len(x|y)
if __name__=='__main__':main()
