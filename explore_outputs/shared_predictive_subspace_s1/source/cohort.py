"""Outcome-independent S1 event roster. Only event metadata and fit membership are read."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
E=ROOT.parent
OLD=E/'gate_conditioned_geometry_r0'
R0=E/'tgn_feature_geometry_r0'
sys.path.insert(0,str(OLD/'source'))
from extract import Dataset

META=['batch','source','destination','time','edge','split','role','node','partner','update_edge','update_time','gap','recency','activity','degree']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_ids(data):
    exclusions=json.loads((E/'gradient_selection_v1/EXCLUSION_SOURCES.json').read_text())
    paths=[Path(row['path']) for row in exclusions]
    paths+=[E/s for s in ['temporal_gradient_reorganization_q0/NEW_ANCHORS.csv','agop_weight_geometry_r0/COHORT.csv','gradient_selection_v1/cohort.csv','gate_conditioned_geometry_r0/seed11/observations.csv','gate_conditioned_geometry_r0/pilot/observations.csv','tgn_feature_explainer_fex0/cohort.csv','historical_feature_explainer_fex1/cohort.csv','tgn_feature_discovery_fex2/cohort.csv','autonomous_tgn_feature_explainer_fex3/cohort.csv','tgn_feature_explainer_fex4/cohort.csv','tgn_feature_explainer_fex4/cross_batch/qualification.csv']]
    ids=set();pairs=set();listing=[]
    for p in paths:
        t=pd.read_csv(p,usecols=lambda c:c in {'dataset','source','destination','edge','query','event_id','anchor_edge','event','update_edge','source_message','destination_message','raw_event','events'})
        if 'dataset' in t:t=t[t.dataset.eq('wikipedia')]
        if {'source','destination'}<=set(t):pairs.update(zip(t.source,t.destination))
        for key in ('edge','query','event_id','anchor_edge','event','update_edge','source_message','destination_message','raw_event'):
            if key in t:ids.update(pd.to_numeric(t[key],errors='coerce').dropna().astype(int))
        if 'events' in t:
            for s in t.events.dropna():
                if str(s).startswith('['):ids.update(int(i) for i in json.loads(s))
        listing.append(dict(path=str(p.relative_to(E)),sha256=digest(p)))
    known=data.events[data.events.idx.isin(ids)]
    return ids, pairs|set(zip(known.u,known.i)), listing

def main():
    data=Dataset()
    seen,excluded,files=read_ids(data)
    fit=pd.read_csv(OLD/'seed11/observations.csv',usecols=META).query("split=='fit'").copy()
    fit['query']=fit.edge
    assert len(fit)==140 and fit.edge.nunique()==70
    for s in (11,29,47):
        reg=pd.read_csv(R0/f'seed{s}/fit_index.csv')
        roles=reg.merge(fit,on=['role','edge','update_edge'],validate='one_to_one')
        assert len(roles)==len(fit)
    fit.to_csv(ROOT/'fit_queries.csv',index=False)
    ufit=set(fit.source);vfit=set(fit.destination);both=ufit|vfit
    donors=set(fit.update_edge);times=data.events.set_index('idx')
    ts=pd.DataFrame({role:{field:float(fit[fit.role==role][field].median()) for field in ('activity','gap','recency')} for role in ['source','destination']})
    groups=data.train_batches+data.val_batches+data.batches(data.test)
    start=len(data.train_batches)+len(data.val_batches);end=len(groups)
    trainnodes=set(data.train.u)|set(data.train.i)
    counts={};last={};cand=[];train_n=len(data.train_batches)
    fit_max=int(fit.batch.max());all_visits={}
    for k,group in enumerate(groups[:-1]):
        s,d,t,e=group
        prev_s={int(n):i for i,n in enumerate(s)};prev_d={int(n):i for i,n in enumerate(d)}
        if k>=fit_max:
            for u,v,z,q in zip(*groups[k+1]):
                if z<=t[-1] or int(u) not in prev_s or int(v) not in prev_d or int(q) in seen or (u,v) in excluded:continue
                left,right=prev_s[int(u)],prev_d[int(v)]
                if e[left] in seen or e[right] in seen:continue
                row=dict(batch=k+1,edge=int(q),query=int(q),source=int(u),destination=int(v),time=float(z),node_group='disjoint' if u not in both and v not in both else 'overlap',both_nodes_in_fit=bool(u in both and v in both),source_in_fit=bool(u in both),destination_in_fit=bool(v in both),training_endpoints_seen=int(u in trainnodes)+int(v in trainnodes),fit_time_distance=float(z-fit.time.max()))
                for role,node,rr,other in [('source',u,left,d[left]),('destination',v,right,s[right])]:
                    gap=float(t[rr]-last.get(node,0));activity=counts.get(node,0)+1
                    row.update({role+'_message':int(e[rr]),role+'_partner':int(other),role+'_update_time':float(t[rr]),role+'_gap':gap,role+'_activity':activity,role+'_recency':float(z-t[rr]),role+'_gap_group':'long' if gap>ts[role]['gap'] else 'short',role+'_activity_group':'high' if activity>ts[role]['activity'] else 'low'})
                cand.append(row)
        for n,idx in (prev_s|prev_d).items():
            counts[n]=counts.get(n,0)+1;last[n]=float(t[idx])
    cand=pd.DataFrame(cand);used=set();used_pairs=set();used_b=set();rows=[]
    def choose(segment, condition, split, w):
        opts=cand[cand.batch.isin(segment)&(cand.node_group==condition)].copy()
        opts['offset']=abs(opts.batch-np.median(segment));opts=opts.sort_values(['offset','batch','edge'])
        for r in opts.drop(columns='offset').to_dict('records'):
            evt={r['source_message'],r['destination_message'],r['edge']};pair=(r['source'],r['destination'])
            if r['batch'] in used_b or used&evt or pair in used_pairs:continue
            rows.append(dict(split=split,window=w,**r));used_b.add(r['batch']);used.update(evt);used_pairs.add(pair);return
        raise AssertionError((split,w,segment,condition))
    for i,seg in enumerate(np.array_split(np.arange(fit_max+1,start),2)):
        choose(seg,['overlap','disjoint'][i],'dev',0)
    for w,window in enumerate(np.array_split(np.arange(start,end),3),start=1):
        for i,sg in enumerate(np.array_split(window,6)):
            for cond in (['disjoint','overlap'] if i%2==0 else ['overlap','disjoint']):choose(sg,cond,'test',w)
    table=pd.DataFrame(rows).sort_values('batch').reset_index(drop=True)
    for name,t in [('cohort',table),('dev_queries',table[table.split=='dev']),('test_queries',table[table.split=='test'])]:
        t.to_csv(ROOT/(name+'.csv'),index=False)
    contexts=[]
    for r in table.to_dict('records'):
        for role in ('source','destination'):
            contexts.append(dict(**r,role=role,node=r[role],partner=r[role+'_partner'],update_edge=r[role+'_message'],update_time=r[role+'_update_time'],activity=r[role+'_activity'],gap=r[role+'_gap'],recency=r[role+'_recency'],activity_group=r[role+'_activity_group'],gap_group=r[role+'_gap_group']))
    pd.DataFrame(contexts).to_csv(ROOT/'context_manifest.csv',index=False)
    paths=['source/cohort.py','cohort.csv','fit_queries.csv','dev_queries.csv','test_queries.csv','context_manifest.csv','PROTOCOL.md']
    (ROOT/'cohort_lock.json').write_text(json.dumps(dict(hashes={s:digest(ROOT/s) for s in paths},thresholds=ts.to_dict(),exclusion_inputs=files,test_native_batch_thirds=[(int(c[0]),int(c[-1])) for c in np.array_split(np.arange(start,end),3)],fit_distinct_endpoints=len(both),seen_fitting_sources=len(ufit),seen_fitting_destinations=len(vfit),previous_event_ids=len(seen),excluded_pairs=len(excluded)),indent=2)+'\n')
    print(table.groupby(['split','window','node_group']).size(),ts)
if __name__=='__main__':main()
