"""Select tractable donors by topology only; include feasibility estimates for extreme/old events."""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from census import ROOT,Dataset,msg_rows,digest

CATEGORIES=['direct','medium','long','tail']
RANDOM_PER_STRATUM=64

def scopes(tab):
    recurrent=tab.loc[tab.route.eq('recurrent')]
    d=recurrent.min_recurrent_depth
    median=int(d.quantile(.5));q75=int(d.quantile(.75));q90=int(np.ceil(d.quantile(.9)))
    # Pure direct when available. A mixed donor is eligible only if no direct-only event exists.
    direct=tab[tab.route=='direct']
    if not len(direct):direct=tab[tab.direct_slots>0]
    return (dict(direct=direct,medium=recurrent[d.between(2,4)],long=recurrent[d.between(median,max(median,q75))],tail=recurrent[d>=q90]),median,q75,q90)


def measure_cones(choices,messages,indices,num_nodes,max_event):
    ids=np.asarray(sorted(set(choices)),dtype=int);nids=len(ids)
    positions=np.full(max_event+1,-1,dtype=np.int32);positions[ids]=np.arange(nids)
    changes=np.zeros((num_nodes,nids),dtype=bool)
    costs=np.zeros((len(messages),nids),dtype=np.int32)
    for b,group in enumerate(messages):
        pos=indices[b]
        if not len(pos):continue
        nodes,peers,ev=[a[pos] for a in group[:3]]
        affected=changes[nodes]|changes[peers]
        current=positions[ev];w=np.flatnonzero(current>=0);affected[w,current[w]]=True
        changes[nodes]=affected
        costs[b]=affected.sum(axis=0)
    return pd.DataFrame(dict(event=ids,active_gru_rows=costs.sum(axis=0),active_batches=(costs!=0).sum(axis=0),max_active_width=costs.max(axis=0)))


def main():
    data=Dataset();groups=data.train_batches+data.val_batches+data.batches(data.test);messages=[msg_rows(g) for g in groups]
    num_nodes=int(max(data.events.u.max(),data.events.i.max()))+1;max_event=int(data.events.idx.max())
    qtab=pd.read_csv(ROOT/'tables/queries.csv')
    excluded=set(json.loads((ROOT/'locks/excluded_ids.json').read_text())['ids'])|set(qtab['query'])
    chosen=[];screened=[];diagnostic=[]
    for q in qtab[qtab.split.isin(['dev','test'])].to_dict('records'):
        tab=pd.read_csv(ROOT/f'tables/events_{q["query"]}.csv.gz',dtype={'path_count':str,'endpoint_paths':str,'neighbor_paths':str})
        pool=tab[~tab.event.isin(excluded)];ranges,med,q75,q90=scopes(pool);listed={};allids=set()
        boundaries=[('earliest',pool.sort_values(['event_batch','event']).iloc[0]),('max_min_depth',pool.sort_values(['min_depth','event'],ascending=[False,True]).iloc[0])]
        for i,(category,subset) in enumerate(ranges.items()):
            sub=subset.sort_values('event').copy()
            if sub.empty:raise ValueError((q,category))
            rng=np.random.default_rng([91371,q['query'],i])
            subset_idx=rng.choice(len(sub),min(len(sub),RANDOM_PER_STRATUM),replace=False)
            cand=set(sub.iloc[subset_idx].event)
            # The shortest multiplicity, latest commit, and oldest commit complement a fixed random screen.
            fewest=sorted(zip(map(int,sub.path_count),sub.event))[:4]
            cand.update(ev for _,ev in fewest)
            cand.update(sub.sort_values(['event_batch','event']).iloc[[0,-1]].event)
            listed[category]=cand;allids.update(cand)
        allids.update(int(row.event) for _,row in boundaries)
        with np.load(ROOT/f'traces/q{q["query"]}.npz') as tr:
            indices=[tr['i'+str(b)] for b in range(q['batch'])]
        costs=measure_cones(allids,messages[:q['batch']],indices,num_nodes,max_event)
        for category,cand in listed.items():
            b=ranges[category].merge(costs,on='event');b=b[b.event.isin(cand)].copy()
            b=b.assign(category=category,split=q['split'],stratum_population=len(ranges[category]),
                       median_threshold=med,p75_threshold=q75,p90_threshold=q90)
            # Minimum active GRU rows; deterministic randomized tie-break for equal-sized cones.
            rng=np.random.default_rng([91372,q['query'],CATEGORIES.index(category)])
            b=b.sort_values('event');b['tie']=rng.permutation(len(b));b=b.sort_values(['active_gru_rows','tie','event'])
            b['enrolled']=False;b.iloc[0,b.columns.get_loc('enrolled')]=True
            r=b.iloc[0].to_dict();r.update(q);r['ordinal']=CATEGORIES.index(category)
            chosen.append(r);screened.append(b);excluded.add(int(r['event']))
        for tag,row in boundaries:
            diag=row.to_dict();diag.update(q);diag['reason']=tag
            diag.update(costs[costs.event==row.event].iloc[0].to_dict());diagnostic.append(diag)
        print(q['query'],[(v['category'],v['event'],v['min_depth'],v['active_gru_rows']) for v in chosen[-4:]],flush=True)
    roster=pd.DataFrame(chosen)
    roster.to_csv(ROOT/'tables/donors.csv',index=False)
    pd.concat(screened).to_csv(ROOT/'tables/structural_cost_screen.csv.gz',index=False)
    pd.DataFrame(diagnostic).to_csv(ROOT/'tables/extreme_feasibility.csv',index=False)
    paths=['source/census.py','source/enroll.py','tables/donors.csv','tables/queries.csv','tables/structural_cost_screen.csv.gz','tables/extreme_feasibility.csv']
    (ROOT/'locks/donors.json').write_text(json.dumps({p:digest(ROOT/p) for p in paths},indent=2)+'\n')
if __name__=='__main__':main()
