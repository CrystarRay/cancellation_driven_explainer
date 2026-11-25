from models import *
def previous(ds):
    P6=EXP/'project_p6_retained_state_search'
    files=['project_p3_balanced_explainer/locks/cohorts.json','project_p4_sota_feature_explainer/COHORT_MANIFEST.json','project_p5_large_scale_feature_benchmark/QUERY_COHORTS.json','project_p6_retained_state_search/locks/cohorts.json','project_p6b_full_sota_benchmark/locks/fresh.json']
    ids=set();pairs=set()
    def visit(x):
        if isinstance(x,list):
            for v in x:visit(v)
        elif isinstance(x,dict):
            if x.get('dataset') in (ds,'wikipedia' if ds=='wiki' else ds) and 'query' in x:
                ids.add(int(x['query']))
                if 'source' in x:pairs.add((int(x['source']),int(x['destination'])))
            for v in x.values():
                if isinstance(v,(list,dict)):visit(v)
    for f in files:
        if (EXP/f).is_file():visit(json.loads((EXP/f).read_text()))
    p2=json.loads((EXP/"project_p2_multibranch/locks/queries.json").read_text())
    ids.update(int(r["query"]) for r in p2 if r["dataset"]==ds)
    if ds!='uci':
        df=pd.read_csv(EXP/'sota_feature_explainer_research/tables'/('queries.csv' if ds=='wiki' else 'reddit_queries.csv'))
        ids.update(df['query']);pairs.update(zip(df.source,df.destination))
    return ids,pairs
def visible(nd,u,v,t):
    nb,ed,ts=nd.get_temporal_neighbor(np.array([u,v]),np.full(2,float(t)),10)
    sub=nd.get_temporal_neighbor(nb.ravel(),ts.ravel(),10)[1]
    return set(np.r_[ed.ravel(),sub.ravel()])-{0}
def run(ds):
    df,x,n=load(ds);train,val,test=parts(df);nd=finder(df,len(n));other=nd
    if ds=='wiki':
        import random
        held=set(random.Random(2020).sample(sorted(set(pd.concat([val,test]).u)|set(pd.concat([val,test]).i)),int(.1*(len(set(df.u)|set(df.i))))))
        tr=train[~train.u.isin(held)&~train.i.isin(held)]
        other=finder(pd.concat([tr,val,test]),len(n))
    times=df.set_index('e_idx').ts;used,pairs=previous(ds);out=[]
    bank=np.random.default_rng(940112).permutation(train.e_idx)[:12000];fit_bank,eval_bank=np.array_split(bank,2)
    for phase,windows in [('dev',np.array_split(val.index.to_numpy(),4)),('test',np.array_split(test.index.to_numpy(),24))]:
        for j,idx in enumerate(windows):
            for ix in idx[len(idx)//2:]:
                z=df.loc[ix];u,v,t,e=int(z.u),int(z.i),float(z.ts),int(z.e_idx)
                if e in used or (u,v) in pairs:continue
                shared=visible(nd,u,v,t)&visible(other,u,v,t)
                ev=sorted([a for a in shared if times.loc[a]<t],key=lambda i:(-times.loc[i],i))[:12]
                if len(ev)<12:continue
                rec=dict(dataset=ds,split=phase,window=j,query=e,source=u,destination=v,time=t,events=ev)
                rng=np.random.default_rng([7821,e]);rec['fit_ids']=rng.choice(fit_bank,160,False)
                widths=[(24,3,8),(48,6,8),(96,12,8)] if ds=='uci' else [(72,3,24),(288,6,48),(576,6,96),(1152,12,96)]
                rec['pools']={str(d):[h*x.shape[1]+int(c) for h,a in enumerate(ev[:ne]) for c in np.random.default_rng([7821,a]).permutation(x.shape[1])[:nc]] for d,ne,nc in widths}
                out.append(rec);used.add(e);pairs.add((u,v));break
            else:raise ValueError((ds,phase,j))
    fitrows=np.unique(np.concatenate([r['fit_ids'] for r in out]));allmean=np.array([x[r['fit_ids']].mean(0,dtype=float) for r in out])
    for r in out:
        cols=np.unique(np.array(next(iter(r['pools'].values())))%x.shape[1]);tag=lambda a:np.asarray(a,dtype='<f8')[cols].tobytes()
        seen={tag(x[r['fit_ids']].mean(0,dtype=float))};fit=[]
        for i in r['fit_ids']:
            v=tag(x[i])
            if v not in seen:fit.append(i);seen.add(v)
            if len(fit)==24:break
        seen.update(tag(v) for v in allmean);seen.update(tag(x[i]) for i in fitrows);held=[]
        for i in np.random.default_rng([7833,r['query']]).permutation(eval_bank):
            v=tag(x[i])
            if v not in seen:held.append(i);seen.add(v)
            if len(held)==8:break
        assert len(fit)==24 and len(held)==8
        r.update(fit=fit,withheld=held)
    dump(ROOT/f'configs/{ds}_cohort.json',out)
if __name__=='__main__':run(sys.argv[1])
