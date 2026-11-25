"""H0 structural enrollment: exact finite-horizon backward GRU/attention dependency graph."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,hashlib,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];EXP=ROOT.parent
sys.path.insert(0,str(EXP/'shared_predictive_subspace_s1/source'))
from cohort import Dataset,read_ids
LOOKBACK=12
CATS=('direct','short','medium','long','mixed')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(path,obj):path.write_text(json.dumps(obj,indent=2,default=lambda x:x.item())+'\n')
def msg_rows(group):
    s,d,t,e=group;n=np.r_[s,d];un,rev=np.unique(n[::-1],return_index=True);ix=len(n)-1-rev
    return un,np.r_[d,s][ix],np.r_[e,e][ix],np.r_[t,t][ix]
def tree(q,finder):
    n2=np.array([q['source'],q['destination']]);t2=np.repeat(float(q['time']),2)
    n1,e2,t1=finder.get_temporal_neighbor(n2,t2,num_neighbors=10)
    n0,e1,t0=finder.get_temporal_neighbor(n1.ravel(),t1.ravel(),num_neighbors=10)
    assert (t1[e2>0]<np.broadcast_to(t2[:,None],t1.shape)[e2>0]).all()
    assert (t0[e1>0]<np.broadcast_to(t1.ravel()[:,None],t0.shape)[e1>0]).all()
    return dict(nodes0=n0.ravel(),nodes1=n1.ravel(),nodes2=n2,edges1=e1,edges2=e2,times0=t0.ravel(),times1=t1.ravel(),times2=t2)
def graph(q,groups,messages,finder):
    b=int(q['batch']);arrays=tree(q,finder)
    slots=Counter(int(e) for l in [1,2] for e in arrays[f'edges{l}'].ravel() if e)
    current=defaultdict(Counter)
    for level in (0,1,2):
        for u,count in Counter(map(int,arrays['nodes'+str(level)])).items():
            if u:current[u][(int(u in arrays['nodes2']),0)]+=count
    # At each boundary, a state path ends in a current endpoint row or another readout row.
    effects=defaultdict(Counter);steps={}
    for j in reversed(range(b-LOOKBACK,b)):
        n,p,e,t=messages[j];use=np.array([int(u) in current for u in n])
        nn,pp,ee=n[use],p[use],e[use];steps[j]=np.flatnonzero(use)
        prev=defaultdict(Counter)
        for u in current.keys()-set(nn):prev[u].update(current[u])
        for u,v,ev in zip(nn,pp,ee):
            ds={(end,k+1):count for (end,k),count in current[u].items()}
            effects[int(ev)].update(ds);prev[int(u)].update(ds);prev[int(v)].update(ds)
        current=prev
    return arrays,slots,effects,steps
def scan():
    start=time.perf_counter();data=Dataset();skip,pairs,files=read_ids(data)
    base=EXP/'shared_predictive_subspace_s1'
    for name in ['fit_queries','dev_queries','test_queries']:
        path=base/(name+'.csv');tab=pd.read_csv(path);pairs.update(zip(tab.source,tab.destination))
        for key in ['edge','query','source_message','destination_message','update_edge']:
            if key in tab:skip.update(tab[key].astype(int))
        files.append(dict(path=str(path.relative_to(EXP)),sha256=digest(path)))
    groups=data.train_batches+data.val_batches+data.batches(data.test);messages=[msg_rows(g) for g in groups]
    finder=data.finder(pd.concat([data.train,data.val,data.test]));teststart=len(data.train_batches)+len(data.val_batches)
    inventory=[];roster=[];qtraces=[];used=set();ts=pd.concat([data.train,data.val,data.test]).set_index('idx')
    lookup={int(ev):j for j,g in enumerate(groups) for ev in g[3]}
    windows=[('dev',part) for part in np.array_split(np.arange(teststart-35,teststart-2),2)]+[('test',part) for part in np.array_split(np.arange(teststart+1,len(groups)),6)]
    for block,(split,span) in enumerate(windows):
        done=False
        for b in sorted(span,key=lambda z:(abs(z-np.median(span)),z)):
            for u,v,t,e in zip(*groups[b]):
                e=int(e)
                if e in skip|used or (u,v) in pairs or t<=max(groups[b-1][2]):continue
                q=dict(split=split,block=block,query=e,batch=int(b),source=int(u),destination=int(v),time=float(t))
                arr,slots,effects,steps=graph(q,groups,messages,finder)
                cand=[]
                for ev in sorted(set(slots)|set(effects)):
                    j=lookup.get(ev)
                    if j is None or j<b-LOOKBACK or j>b:continue
                    row=ts.loc[ev];direct=slots.get(ev,0); paths=effects.get(ev,Counter());mins=min((k for end,k in paths),default=0);maxd=max((k for end,k in paths),default=0)
                    category='mixed' if direct and paths else 'direct' if direct else 'short' if mins==1 else 'medium' if mins<=3 else 'long'
                    good=ev not in skip|used and ev!=e and row.ts<t
                    cand.append(dict(**q,event=ev,event_batch=j,category=category,min_depth=0 if direct else mins,max_depth=maxd,min_recurrent_depth=mins,direct_slots=direct,path_count=direct+sum(paths.values()),endpoint_paths=sum(value for (end,k),value in paths.items() if end),neighbor_paths=sum(value for (end,k),value in paths.items() if not end),recurrent_depth_hist=json.dumps(dict(sorted(Counter({int(k):sum(z for (_,kk),z in paths.items() if kk==k) for _,k in paths}).items()))),event_u=int(row.u),event_v=int(row.i),event_time=float(row.ts),age=float(t-row.ts),eligible=int(good)))
                candidates=pd.DataFrame(cand)
                if not len(candidates):continue
                avail=candidates[candidates.eligible==1]
                if set(avail.category)!=set(CATS):
                    qtraces.append(dict(**q,admitted=False,missing=','.join(sorted(set(CATS)-set(avail.category)))));continue
                picks=[]
                for cat in CATS:
                    sub=avail[avail.category==cat]
                    rng=np.random.default_rng([629311,e,CATS.index(cat)])
                    r=sub.iloc[rng.integers(len(sub))].to_dict();picks.append(r)
                selected={int(r['event']) for r in picks}
                for r in cand:r['selected']=int(r['event'] in selected)
                inventory.extend(cand);roster.extend(picks);used.update(selected|{e});pairs.add((u,v))
                out=ROOT/'traces'/f'q{e}.npz'
                np.savez_compressed(out,**arr,**{f'i{j}':ids for j,ids in steps.items()})
                allrows=sum(len(g[3]) for g in groups[b-LOOKBACK:b])+sum((groups[b][2]<t))
                qtraces.append(dict(**q,admitted=True,missing='',raw_eligible_time_ids=allrows,structural_connected_in_scope=len(cand),registry_eligible=len(avail),outside_lookback_direct=sum(int(lookup.get(ev,-1)<b-LOOKBACK) for ev in slots),ancestor_update_records=sum(map(len,steps.values()))))
                done=True;break
            if done:break
        if not done:raise RuntimeError(f'No complete structural block {block}')
    pd.DataFrame(roster).to_csv(ROOT/'cohort.csv',index=False)
    pd.DataFrame(inventory).to_csv(ROOT/'tables/candidate_inventory.csv.gz',index=False)
    pd.DataFrame(qtraces).to_csv(ROOT/'tables/query_screen.csv',index=False)
    js(ROOT/'locks/cohort.json',dict(lookback=LOOKBACK,excluded=files,excluded_event_count=len(skip),cohort_sha256=digest(ROOT/'cohort.csv'),query_screen=digest(ROOT/'tables/query_screen.csv'),inventory=digest(ROOT/'tables/candidate_inventory.csv.gz'),design=digest(Path(__file__)),seconds=time.perf_counter()-start))
    print(pd.DataFrame(roster).groupby(['split','category']).size())
if __name__=='__main__':scan()
