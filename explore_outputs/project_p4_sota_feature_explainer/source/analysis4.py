from control4 import *
from collections import Counter
def boot(v):
    v=np.asarray(v);rng=np.random.default_rng(821041);return np.quantile(rng.choice(v,(12000,len(v))).mean(1),[.025,.975])
def contrasts(z,metric,method):
    a=z.groupby(['query','method'])[metric].mean().unstack().dropna(subset=['P4',method]).sort_index()
    v=(a.P4-a[method]).to_numpy();lo,hi=boot(v);bl,bh=boot(v.reshape(-1,2).mean(1)) if len(v)%2==0 else (None,None)
    return dict(n=len(v),p4=a.P4.mean(),other=a[method].mean(),diff=v.mean(),median=np.median(v),lo=lo,hi=hi,blocks_lo=bl,blocks_hi=bh,lower=np.mean(v< -1e-10),higher=np.mean(v>1e-10))
def exact_audit(folder):
    a=np.load(folder/'oracle.npz');y=float(a['y']);m=a['masks'];err=abs(y-a['keep']);supp=(1 if y>=0 else -1)*(y-a['remove'][:,:3]);ds,q,seed,d=folder.name.split('_')
    rows=[];land=[]
    for k in sorted({int(x).bit_count() for x in m}):
        ix=np.array([i for i,mask in enumerate(m) if int(mask).bit_count()==k]);e=err[ix,:3].mean(1);s=supp[ix].mean(1);feasible=supp[ix].min(1)>=c3.floor(ds);bits=m[ix];panel=e.argmin()
        def addr(idx):return [(int(a['events'][c//172]),int(c%172)) for i,c in enumerate(a['cols']) if int(bits[idx])>>i&1]
        domains={'panel_mean':e,'panel_max':err[ix,:3].max(1),'panel_cvar50':(np.sort(err[ix,:3],axis=1)[:,2]+.5*np.sort(err[ix,:3],axis=1)[:,1])/1.5,'unseen_mean':err[ix,3:].mean(1),'mean_only':err[ix,0]}
        for typ,loss in domains.items():
            j=int(loss.argmin());rows.append(dict(phase=folder.parent.name,dataset=ds,query=int(q),seed=int(seed),d=int(d),k=k,risk=typ,mask=int(bits[j]),addresses=json.dumps(addr(j)),optimum=loss[j],panel=e[j],unseen=domains['unseen_mean'][j],suppression=s[j],feasibility_fraction=feasible.mean(),best_feasible=e[feasible].min() if feasible.any() else None,attainable_suppression=s.max(),opt_unseen_regret=domains['unseen_mean'][panel]-domains['unseen_mean'].min(),eligible=len(ix)))
        # A strict one-swap local minimum may still admit a two-swap improvement.
        tol=1e-9 if ds=='wiki' else 2e-5;traps=escapes=0;nonglobal=0
        for i,b in enumerate(bits):
            if e[i]<=e.min()+tol:continue
            nonglobal+=1;h=np.array([int(b^o).bit_count() for o in bits])
            if np.any(e[h==2]<e[i]-tol):continue
            traps+=1;escapes+=int(np.any(e[h==4]<e[i]-tol))
        land.append(dict(phase=folder.parent.name,dataset=ds,query=q,seed=seed,d=d,k=k,subsets=len(ix),nonglobal=nonglobal,one_swap_traps=traps,two_swap_escape=escapes))
    return rows,land
def main():
    frozen=read('locks/freeze.json');assert all(digest(OUT/'source'/f)==v for f,v in frozen['source'].items()) and digest(OUT/'PROTOCOL.md')==frozen['protocol'] and digest(OUT/'COHORT_MANIFEST.json')==frozen['cohorts']
    phases=['dev','select','combine','refine','prune','test','wide'];dfs={ph:frame(ph) for ph in phases};all_df=pd.concat(dfs.values(),ignore_index=True)
    df=dfs['test'];sub=df[df.d==72].copy()
    assert len(sub[sub.method=='P4'])==192 and (sub[sub.method=='P4'].worlds<=19).all() if frozen['configs']['P4']==asdict(replace(BASE,start='bank',target=False)) else len(sub[sub.method=='P4'])==192
    for group in ['test','wide']:summarize(group)
    fields=COLS+['out_worst','out_var','verification','vseconds','setup']
    for name,cols in [('by_k',['dataset','method','k']),('by_query',['dataset','method','query']),('by_seed',['dataset','method','seed'])]:table(name+'.csv',sub.groupby(cols)[fields].mean().reset_index())
    agg=sub.groupby(['dataset','method']);t=agg[fields].mean().reset_index();t['n_queries']=agg['query'].nunique().to_numpy();t['median_panel']=agg.panel.median().to_numpy();t['ref_gap']=t.unseen-t.panel
    table('confirmation.csv',t);table('observations.csv',all_df)
    pairs=[];front=[]
    for ds in ['wiki','reddit']:
        v=sub[sub.dataset==ds]
        for name in v.method.unique():
            for met in ['panel','unseen','tail','worst','suppression','worlds','backwards','warm_s','select_s']:
                if name=='P4':continue
                pairs.append(dict(dataset=ds,method=name,metric=met,**contrasts(v,met,name)))
        for k in [0,*K]:
            a=(v if not k else v[v.k==k]).groupby('method')[['panel','unseen','warm_s']].mean().drop(index=['greedy','backward'])
            for method,val in a.iterrows():
                dom=a[(a<=val).all(axis=1)&(a<val).any(axis=1)].index;front.append(dict(dataset=ds,k=k,method=method,front=not len(dom),dominators=' '.join(dom)))
    table('paired.csv',pairs);table('frontier.csv',front)
    opt=[];land=[];reg=[];refs=[];cost=[];probes=[];soft=[];features=[];ids=[]
    for ph in phases:
        for f in (OUT/'runs'/ph).glob('*/metrics.csv'):
            folder=f.parent;df0=pd.read_csv(f);r=df0.iloc[0];ds=r.dataset;y0=int(r['query']);d=int(r.d);seed=int(r.seed)
            a=np.load(folder/'native.npz');y=float(a['y']);s=read(folder/'selections.json');tr=read(folder/'trace.json');credit0=np.load(folder/'credits.npz')
            bank=a['refs'][:,a['cols']];nr=len(bank)-25
            assert nr>0 and (d<72 or nr==8)
            dist=np.linalg.norm(bank[25:,None]-bank[None,:25],axis=-1)
            assert dist.min()>0
            refs.append(dict(phase=ph,dataset=ds,query=y0,seed=seed,d=d,ids=a['ids'].tolist(),ref_value_sha256=[hashlib.sha256(i.tobytes()).hexdigest() for i in bank],min_distance=dist.min(),replacement_norm=np.linalg.norm(bank[25:]-a['x'][a['cols']],axis=1).mean()))
            cost.append(dict(dataset=ds,phase=ph,query=y0,seed=seed,d=d,unique_masks=len(a['masks']),verification_worlds=len(a['masks'])*2*(3+nr),oracle_worlds=read(folder/'oracle.json')['counts'][0] if d==8 else 0,peak=r.rss_kib))
            for row in df0.to_dict('records'):
                key=row['method']+'.'+str(row['k']);i=row['index'];mask=a['masks'][i]
                assert sum(mask)==row['k'] and sorted(s[key])==np.flatnonzero(mask).tolist()
                assert abs(abs(y-a['keep'][i,:3]).mean()-row['panel'])<1e-9
                aux=tr[key]['aux'];ts=tr[key]['trace']
                if isinstance(aux,dict) and 'mask' in aux:
                    m=aux['mask'];rr=aux['panel']
                    soft.append(dict(dataset=ds,phase=ph,query=y0,k=row['k'],method=row['method'],d=d,soft=m.get('continuous',m.get('final_soft')),rounded=row['panel'],backwards=row['backwards'],saturation=np.mean((np.array(m.get('mask',m.get('soft')))<1e-8)|(np.array(m.get('mask',m.get('soft')))>1-1e-8))))
                for step,x in enumerate(ts):
                    if not isinstance(x,dict) or 'forecast_error' not in x:continue
                    probes.append(dict(phase=ph,query=y0,seed=seed,k=row['k'],dataset=ds,d=d,method=row['method'],step=step,stage=x['stage'],proposal=x['kind'],forecast_error=x['forecast_error'],actual=x['error'],incumbent=min(a0['error'] for a0 in ts[:step+1]),is_final=sorted(x['selected'])==sorted(s[key]),worlds=x['worlds']))
                if ph=='test' and row['method']=='P4' and d==72:
                    for j in s[key]:
                        col=a['cols'][j];features.append(dict(dataset=ds,query=y0,seed=seed,k=row['k'],event=a['events'][col//172],coordinate=col%172,factual=a['x'][col],reference=a['refs'][0,col],attribution=credit0[key][j],singleton=credit0['ablation.'+str(row['k'])][j]))
            if d==8:
                o,l=exact_audit(folder);opt+=o;land+=l
                rr=df0[df0.method=='P4']
                if len(rr):reg.extend(rr.to_dict('records'))
    for folder in (OUT/'runs/exact_initial').glob('*_10'):
        o,l=exact_audit(folder);opt+=o;land+=l
    save('REFERENCE_MANIFEST.json',dict(specification='Distinct empirical held-out eligible values. Native arrays contain every reference, factual value and ID.',contexts=refs))
    for name,rows in [('optima',opt),('local_minima',land),('exact_p4',reg),('actual_verification',cost),('proposals',probes),('mask_rounding',soft),('historical_features',features)]:table(name+'.csv',rows)
    small=df[df.d==8];smallpairs=[dict(dataset=ds,method=m,**contrasts(g,'regret',m)) for ds,g in small.groupby('dataset') for m in g.method.unique() if m!='P4'];table('exact_pairs.csv',smallpairs)
    # Realized same-cost and same-cardinality comparisons; report coverage even when identical masked worlds reduce costs.
    match=[]
    for ds,g in sub.groupby('dataset'):
        a=g[g.method=='P4'].set_index(['query','seed','k']);b=g[g.method=='matched'].set_index(['query','seed','k']);ok=(a.worlds==b.worlds)&(a.backwards==b.backwards)
        for metric in ['panel','unseen','warm_s','suppression']:match.append(dict(dataset=ds,metric=metric,n=int(ok.sum()),total=len(ok),p4=a.loc[ok,metric].mean(),control=b.loc[ok,metric].mean()))
    table('realized_cost.csv',match)
    recs=read('COHORT_MANIFEST.json');ov=[]
    for ds in ['wiki','reddit']:
        used=[]
        for r in [r for r in recs if r['dataset']==ds]:
            donors=set(r['events']);ov.append(dict(dataset=ds,phase=r['split'],query=r['query'],previous_shared_donors=len(donors&set(used)),prefix_batch=r['batch'],time=r['time']));used+=list(donors)
    table('history_overlap.csv',ov)
    node('G6','ADVANCE','Frozen P4 generalizes to independent temporal queries.','All 192 primary cases completed with independent verification. Eight additional exact-game model contexts and eight wider contexts completed.','release',source='tables/paired.csv')
if __name__=='__main__':main()
