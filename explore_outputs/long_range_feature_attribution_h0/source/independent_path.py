"""Forward dependency count, independently of the enrollment's backward traversal."""
from collections import Counter
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'audit';EXP=ROOT.parent
sys.path.insert(0,str(EXP/'temporal_sensitivity_sota_v1'))
from common_k import Dataset,model,empty,replay_step,logits,parameter_hash
def selected(g):
    s,d,t,e=g
    pick={}
    for u,v,ev in zip(s,d,e):
        pick[int(u)]=(int(v),int(ev));pick[int(v)]=(int(u),int(ev))
    return pick
def retrieval(finder,q):
    n=np.asarray([q['source'],q['destination']]);t=np.repeat(q['time'],2)
    nodes=n.tolist();slots=[]
    for _ in range(2):
        child,edges,ct=finder.get_temporal_neighbor(n,t,num_neighbors=10)
        real=edges.ravel()>0
        assert (ct.ravel()[real]<np.repeat(t,10)[real]).all()
        n=child.ravel()[real];t=ct.ravel()[real];nodes.extend(n.tolist());slots.extend(edges.ravel()[real].tolist())
    return Counter(nodes),Counter(slots)
def descendants(groups,uses,q):
    start=int(q['event_batch']);end=int(q['batch']);ev=int(q['event']);current={}
    for j in range(start,end):
        nxt=current.copy()
        for u,(v,e) in selected(groups[j]).items():
            paths=Counter({i+1:c for i,c in (current.get(u,Counter())+current.get(v,Counter())).items()})
            if e==ev:paths[1]+=1
            if paths:nxt[u]=paths
        current=nxt
    ends={q['source'],q['destination']};endpaths=0;allpaths=Counter()
    for u,ct in uses.items():
        for depth,n in current.get(u,{}).items():
            total=ct*n;allpaths[depth]+=total
            if u in ends:endpaths+=total
    return allpaths,endpaths
def active_masks(groups,uses,q):
    start=int(q['event_batch']);end=int(q['batch']);event=int(q['event'])
    ancestors=set(uses);back={}
    for j in reversed(range(start,end)):
        back[j]=ancestors.copy()
        ancestors|={v for u,(v,_) in selected(groups[j]).items() if u in back[j]}
    active=set();out={}
    for j in range(start,end):
        touched={u for u,(v,e) in selected(groups[j]).items() if e==event or u in active or v in active}
        out[j]=sorted(touched & back[j]);active|=touched
    return out
def audit():
    tab=pd.read_csv(ROOT/'cohort.csv');reg=json.loads((ROOT/'locks/cohort.json').read_text())
    assert hashlib.sha256((ROOT/'cohort.csv').read_bytes()).hexdigest()==reg['cohort_sha256']
    data=Dataset();groups=data.train_batches+data.val_batches+data.batches(data.test)
    all_events=pd.concat([data.train,data.val,data.test])
    finder=data.finder(all_events); rec=[]
    heldout=set(tab.event)|set(tab['query']);queries=set(zip(tab.source,tab.destination))
    for item in reg['excluded']:
        path=EXP/item['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        old=pd.read_csv(path)
        if 'dataset' in old:old=old[old.dataset=='wikipedia']
        for c in ('query','edge','event','event_id','raw_event','source_message','destination_message','update_edge','anchor_edge'):
            if c in old:
                ids=set(pd.to_numeric(old[c],errors='coerce').dropna().astype(int))
                assert not heldout.intersection(ids),(path,c,heldout.intersection(ids))
        if {'source','destination'}<=set(old):
            assert not queries&set(zip(old.source,old.destination)),path
    for q in tab.to_dict('records'):
        uses,slots=retrieval(finder,q)
        hist,ep=descendants(groups,uses,q)
        saved={int(k):v for k,v in json.loads(q['recurrent_depth_hist']).items()}
        assert dict(hist)==saved and ep==q['endpoint_paths'] and slots[q['event']]==q['direct_slots'],q
        assert ep+q['neighbor_paths']+slots[q['event']]==q['path_count']
        nodes=[q['event_u'],q['event_v']]
        sub=all_events[all_events.ts<q['event_time']]
        info=dict(source_earlier_events=int((sub.u==nodes[0]).sum()),dest_earlier_events=int((sub.i==nodes[1]).sum()))
        rec.append(dict(**q,**info,reproduced_path_count=sum(hist.values())+slots[q['event']],num_exact_commits_with_causal_updated_nodes=sum(bool(ids) for ids in active_masks(groups,uses,q).values())))
    pd.DataFrame(rec).to_csv(OUT/'independent_path_counts.csv',index=False)
if __name__=='__main__':audit()
