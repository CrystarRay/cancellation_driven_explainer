"""Exhaustive structural query/event census. Counts within-GRU dependencies at state granularity."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parent
H0 = EXP / 'long_range_feature_attribution_h0'
sys.path.insert(0, str(H0/'source'))
from depth_graph import Dataset, digest, msg_rows, read_ids, tree


def register(data, groups):
    skip, pairs, files = read_ids(data)
    for name in ['fit_queries','dev_queries','test_queries']:
        path = EXP/'shared_predictive_subspace_s1'/(name+'.csv')
        tab = pd.read_csv(path)
        pairs.update(zip(tab.source,tab.destination))
        for key in ['edge','query','source_message','destination_message','update_edge']:
            if key in tab:
                skip.update(tab[key].astype(int))
        files.append(dict(path=str(path.relative_to(EXP)),sha256=digest(path)))
    hist = pd.read_csv(H0/'cohort.csv')
    files.append(dict(path=str((H0/'cohort.csv').relative_to(EXP)),sha256=digest(H0/'cohort.csv')))
    skip.update(hist.event); skip.update(hist['query']); pairs.update(zip(hist.source,hist.destination))
    fields = ['query','source','destination','time','batch']
    queries = hist[hist.split.eq('test')][fields].drop_duplicates().sort_values('batch').copy()
    queries['split'] = ['dev','dev','census','census','census','census']
    used_batches = set(hist.batch)
    # Use only targets after both H1 development queries. Four later nonoverlapping windows.
    new = []
    for window in np.array_split(np.arange(int(queries.batch.iloc[1])+1,len(groups)),4):
        found = False
        for b in sorted(window,key=lambda bb:(abs(bb-np.median(window)),bb)):
            if b in used_batches:
                continue
            for u,v,t,e in zip(*groups[b]):
                if e not in skip and (u,v) not in pairs and t>groups[b-1][2].max():
                    new.append(dict(split='test',batch=int(b),query=int(e),source=int(u),destination=int(v),time=float(t)))
                    used_batches.add(int(b)); skip.add(int(e)); pairs.add((u,v)); found=True; break
            if found:
                break
        assert found
    queries = pd.concat([queries,pd.DataFrame(new)],ignore_index=True)
    queries.to_csv(ROOT/'tables/queries.csv',index=False)
    (ROOT/'locks/query_census.json').write_text(json.dumps(dict(registry=files,query_sha256=digest(ROOT/'tables/queries.csv')),indent=2)+'\n')
    return queries,skip


def merge(old, new):
    if old is None: return new
    lo,hi,paths,ep = old
    return min(lo,new[0]),max(hi,new[1]),paths+new[2],ep+new[3]


def census(q, groups, messages, finder, batch_of, data_ts):
    tree_fields=tree(q,finder)
    slots = Counter(int(e) for k in (1,2) for e in tree_fields[f'edges{k}'].ravel() if e)
    nodes = Counter(int(u) for k in (0,1,2) for u in tree_fields[f'nodes{k}'].ravel() if u)
    endpoints = {q['source'],q['destination']}
    states = {node:(0,0,count,count*int(node in endpoints)) for node,count in nodes.items()}
    donors={}; uses=Counter(); trace={}; census_groups=[]
    history_prefix_cells = sum(len(g[3]) for g in groups[:q['batch']])+int((groups[q['batch']][2]<q['time']).sum())
    for b in reversed(range(q['batch'])):
        ns,peers,events,_=messages[b]
        idx=np.fromiter((i for i,node in enumerate(ns) if int(node) in states),dtype=np.int32)
        trace['i'+str(b)] = idx
        old = [(int(ns[i]),int(peers[i]),int(events[i]),states[int(ns[i])]) for i in idx]
        for node,_,_,_ in old: del states[node]
        # Count all structural uses, including carries from untouched rows, before collapsing at a state.
        parents=Counter(states.keys())
        for node,peer,e,(lo,hi,count,ep) in old:
            ext=(lo+1,hi+1,count,ep)
            donors[e]=merge(donors.get(e),ext); uses[e]+=1
            for u in (node,peer):
                states[u]=merge(states.get(u),ext);parents[u]+=1
        census_groups.append(dict(query=q['query'],batch=b,updated_rows=len(old),pre_state_rows=len(parents),
                                  shared_parent_rows=sum(n>1 for n in parents.values()),max_fanout=max(parents.values(),default=0)))
    rows=[]
    for e in sorted(set(donors)|set(slots)):
        lo,hi,recurrent,endpoint=donors.get(e,(-1,0,0,0)); read=slots.get(e,0)
        rows.append(dict(query=q['query'],event=e,event_batch=batch_of[e],age=float(q['time']-data_ts[e]),
                         route='mixed' if read and recurrent else 'direct' if read else 'recurrent',
                         min_depth=0 if read else lo,min_recurrent_depth=lo,max_depth=hi,
                         path_count=recurrent+read,endpoint_paths=endpoint,neighbor_paths=recurrent-endpoint,
                         selected_uses=uses[e],direct_slots=read))
    tab=pd.DataFrame(rows)
    tab.to_csv(ROOT/f'tables/events_{q["query"]}.csv.gz',index=False)
    np.savez_compressed(ROOT/f'traces/q{q["query"]}.npz',**tree_fields,**trace)
    summary=dict(**q,chronological=history_prefix_cells,connected=len(rows),raw_addresses=172*len(rows),
                 unique_readout_memory_rows=len(nodes),readout_memory_appearances=sum(nodes.values()),
                 direct_events=len(slots),direct_slots=sum(slots.values()),recurrent_events=len(donors),recurrent_injections=sum(uses.values()),
                 dual_recipient_events=sum(n>1 for n in uses.values()),reused_events=int(((tab.direct_slots+tab.selected_uses)>1).sum()),
                 active_gru_rows=sum(v['updated_rows'] for v in census_groups),shared_parent_rows=sum(v['shared_parent_rows'] for v in census_groups),
                 maximum_parent_fanout=max(v['max_fanout'] for v in census_groups))
    for route in ['direct','mixed','recurrent']:summary[route+'_only' if route!='mixed' else 'mixed']=int((tab.route==route).sum())
    for col in ['min_depth','max_depth','age']:
        for quantile in [0,.5,.9,.99,1]:summary[f'{col}_p{int(100*quantile)}']=float(tab[col].quantile(quantile))
    summary['max_path_count']=str(max(tab.path_count))
    return tab,summary,census_groups


def main():
    start=time.perf_counter()
    d=Dataset();groups=d.train_batches+d.val_batches+d.batches(d.test)
    batch_of={int(e):i for i,g in enumerate(groups) for e in g[3]}
    messages=[msg_rows(group) for group in groups];hist=pd.concat([d.train,d.val,d.test]);finder=d.finder(hist)
    ts=hist.set_index('idx').ts.to_dict()
    queries,skip=register(d,groups);summaries=[];allstates=[];histogram=[]
    for q in queries.to_dict('records'):
        tab,summary,states=census(q,groups,messages,finder,batch_of,ts)
        allstates.extend(states);summaries.append(summary)
        histogram.append(tab.groupby(['route','min_depth','max_depth']).size().rename('events').reset_index().assign(query=q['query']))
        print(q['query'],summary['connected'],summary['min_depth_p50'],summary['min_depth_p90'],summary['min_depth_p99'],summary['min_depth_p100'],flush=True)
    pd.DataFrame(summaries).to_csv(ROOT/'tables/populations.csv',index=False)
    pd.DataFrame(allstates).to_csv(ROOT/'tables/state_reuse.csv.gz',index=False)
    pd.concat(histogram).to_csv(ROOT/'tables/full_depth_distribution.csv.gz',index=False)
    excluded={'ids':sorted(map(int,skip))}
    (ROOT/'locks/excluded_ids.json').write_text(json.dumps(excluded)+'\n')
    print('seconds',time.perf_counter()-start)
if __name__=='__main__':main()
