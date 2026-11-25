"""Preserve repeated worlds, seeds and budgets when resampling unique targets."""
from p_core import *
import ast
def table(name,frame):
    frame.to_csv(ROOT/f'tables/{name}.csv',index=False)
def ci(v):
    v=np.asarray(v);r=np.random.default_rng(4801)
    return np.quantile(v[r.integers(len(v),size=(10000,len(v)))].mean(1),[.025,.975])
def main():
    groups=[];overlap=[];paths=[];prefixes=[];ident=[]
    for stage,expected in [('dev',12),('test',36),('reddit',8)]:
        folders=sorted((ROOT/'runs'/stage).glob('*/revised.csv'))
        assert len(folders)==expected,(stage,len(folders))
        for file in folders:
            p=file.parent
            df=pd.concat([pd.read_csv(p/'stats.csv'),pd.read_csv(file)],ignore_index=True)
            assert not df.duplicated(['query','seed','method','k']).any()
            df['split']=stage;groups.append(df)
            q=int(df['query'].iloc[0]);seed=int(df.seed.iloc[0]);arr=np.load(p/'scores.npz')
            masks=json.loads((p/'revision_lock.json').read_text())
            refs=arr['refs'][:,arr['columns']]
            dig=[hashlib.sha256(v.tobytes()).hexdigest() for v in refs]
            ident.append(dict(split=stage,query=q,seed=seed,unique_three=len(set(dig[:3])),fourth_equal=dig[3] in dig[:3],largest_ref_distance=np.max(np.linalg.norm(refs[:3]-refs[0],axis=1))))
            original=json.loads((p/'lock.json').read_text())['selections']
            for k in BUDGETS:
                st=masks['selections'][str(('anchored',k))]
                gradient=arr['gradient'][0,st];sing=arr['singletons'][0,st];mat=abs(sing)>1e-7
                for name in ['owen_rank','gradient_rank','greedy6']:
                    alt=original[str((name,k))]
                    overlap.append(dict(split=stage,query=q,seed=seed,k=k,competitor=name,jaccard=len(set(st)&set(alt))/len(set(st)|set(alt)),credit_mae=np.mean(abs(gradient-sing)),material=int(mat.sum()),sign_matches=int((np.sign(gradient[mat])==np.sign(sing[mat])).sum())))
                trace=masks['trace'][str(('anchored',k))]
                for end in [1,2,4,6]:
                    er=min(max(abs(df.prediction.iloc[0]-np.array(v))) for _,v in trace[:end])
                    prefixes.append(dict(split=stage,query=q,seed=seed,k=k,masks=end,worst=er))
                for i in st:
                    ev,j=divmod(int(arr['columns'][i]),172)
                    paths.append(dict(split=stage,query=q,seed=seed,k=k,event=int(arr['events'][ev]),coordinate=j,attribution=arr['gradient'][0,i],singleton=arr['singletons'][0,i]))
    df=pd.concat(groups,ignore_index=True);table('all_results',df);table('feature_selections',pd.DataFrame(paths));table('reference_panel',pd.DataFrame(ident));table('prefix',pd.DataFrame(prefixes));table('overlap',pd.DataFrame(overlap))
    metrics=['worst','unseen','absolute','removal','meanref','probability','seconds','verify_s','forwards','backwards','rss_kib']
    table('method_summary',df.groupby(['split','method'])[metrics].mean().reset_index())
    for x in ['seed','k','query']:
        table('per_'+x,df.groupby(['split',x,'method'])[metrics].mean().reset_index())
    dfs=[]
    for stage,g in df.groupby('split'):
        z=g.groupby(['query','method']).worst.mean().unstack()
        for m in z:
            d=z[m]-z.anchored;lo,hi=ci(d)
            dfs.append(dict(split=stage,method=m,queries=len(d),mean_gain=d.mean(),median_gain=d.median(),low=lo,high=hi,wins=int((d>0).sum()),losses=int((d<0).sum()),median_error=z[m].median()))
    table('paired',pd.DataFrame(dfs))
    z=df[df.split=='test'].copy();z['window']=z['query'].map(dict(zip(registry().query("split=='test'").index,np.repeat([1,2,3],4))));table('per_window',z.groupby(['window','method'])[metrics].mean().reset_index())
if __name__=='__main__':main()
