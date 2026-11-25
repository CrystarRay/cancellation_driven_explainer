"""Recover shortest and longest structural route witnesses from the sealed native schedules."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from depth_graph import ROOT,Dataset,LOOKBACK,msg_rows
def main():
    d=Dataset();groups=d.train_batches+d.val_batches+d.batches(d.test);msgs=[msg_rows(g) for g in groups];roster=pd.read_csv(ROOT/'cohort.csv');out=[]
    for r in roster.itertuples():
        cur={};b=r.batch
        with np.load(ROOT/'traces'/f'q{r.query}.npz') as a:
            options=[]
            for j in range(b-LOOKBACK,b):
                n,p,e,t=msgs[j];need=a[f'i{j}'];new={}
                for u,v,ev in zip(n[need],p[need],e[need]):
                    paths=([[]] if ev==r.event else [])+cur.get(int(u),[])+cur.get(int(v),[])
                    if not paths:continue
                    prev=[min(paths,key=len),max(paths,key=len)]
                    own=dict(batch=j,node=int(u),partner=int(v),selected_event=int(ev));new[int(u)]=[x+[own] for x in prev]
                cur.update(new)
            for l in (0,1,2):
                for slot,u in enumerate(a[f'nodes{l}']):
                    for path in cur.get(int(u),[]):options.append((path,dict(branch='memory',level=l,slot=slot,node=int(u))))
                if l:
                    for parent,slot in np.argwhere(a[f'edges{l}']==r.event):
                        options.append(([],dict(branch='direct',level=l,parent_slot=int(parent),neighbor_slot=int(slot))))
            for name,fun in [('shortest',min),('longest',max)]:
                path,sink=fun(options,key=lambda q:len(q[0]))
                assert len(path)==(r.min_depth if name=='shortest' else r.max_depth)
                out.append(dict(query=r.query,event=r.event,category=r.category,witness=name,depth=len(path),gru_commits=json.dumps(path),readout_sink=json.dumps(sink)))
    pd.DataFrame(out).to_csv(ROOT/'traces/path_witnesses.csv',index=False)
if __name__=='__main__':main()
