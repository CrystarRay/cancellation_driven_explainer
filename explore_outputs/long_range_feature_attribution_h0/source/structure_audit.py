"""Complete structural historical reach counts and enrolled donor activity before attribution."""
from collections import Counter
import numpy as np,pandas as pd
from depth_graph import ROOT,Dataset,LOOKBACK,msg_rows
def main():
    data=Dataset();groups=data.train_batches+data.val_batches+data.batches(data.test);rows=[msg_rows(g) for g in groups]
    cohort=pd.read_csv(ROOT/'cohort.csv');universe=[];activity=[]
    for query,tab in cohort.groupby('query'):
        q=tab.iloc[0];b=int(q.batch)
        with np.load(ROOT/'traces'/f'q{query}.npz') as a:
            final=set(int(u) for k in [0,1,2] for u in a[f'nodes{k}'] if u)
            direct=set(int(e) for k in [1,2] for e in a[f'edges{k}'].ravel() if e)
        need=final.copy();allrec=set();scoped=set()
        for j in reversed(range(b)):
            ns,peers,edges,_=rows[j];mask=np.array([int(n) in need for n in ns]);parents=peers[mask];events=edges[mask]
            need.update(parents.tolist());allrec.update(events.tolist())
            if j>=b-LOOKBACK:scoped.update(events.tolist())
        ids={int(ev) for j in range(b-LOOKBACK,b) for ev in groups[j][3]}
        ids.update(groups[b][3][groups[b][2]<q.time].tolist())
        seen_all=set(int(ev) for j in range(b) for ev in groups[j][3])|set(groups[b][3][groups[b][2]<q.time].tolist())
        universe.append(dict(query=query,split=q.split,all_observed_eligible_events=len(seen_all),
                structurally_connected_all_history=len(direct|allrec),full_history_recurrent=len(allrec),
                full_history_direct=len(direct),scoped_chronological_events=len(ids),scoped_connected=len((direct|scoped)&ids),
                outside_window_connected=len((direct|allrec)-ids),outside_window_unattempted=len((direct|allrec)-ids)))
        for r in tab.itertuples():
            j=r.event_batch;before=groups[:j];records=[]
            for node in [r.event_u,r.event_v]:
                seen=[i for i,g in enumerate(before) if node in g[0] or node in g[1]]
                count=sum(int(np.sum(g[0]==node)+np.sum(g[1]==node)) for g in before)
                records.append((count,len(seen),j-seen[-1] if seen else -1))
            activity.append(dict(query=query,event=r.event,category=r.category,event_batch=j,query_batch=b,
                    elapsed_native_batches=b-j,donor_src_prior_interactions=records[0][0],donor_dst_prior_interactions=records[1][0],
                    donor_src_prior_commits=records[0][1],donor_dst_prior_commits=records[1][1],
                    donor_src_commit_gap=records[0][2],donor_dst_commit_gap=records[1][2]))
    pd.DataFrame(activity).to_csv(ROOT/'tables/donor_activity.csv',index=False)
    pd.DataFrame(universe).to_csv(ROOT/'tables/history_coverage.csv',index=False)
if __name__=='__main__':main()
