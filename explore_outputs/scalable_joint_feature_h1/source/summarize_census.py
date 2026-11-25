"""Structural transfer, shared ancestors, population weighting and measured-depth visualization."""
from collections import Counter
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from census import ROOT, Dataset, msg_rows


def main():
    out=ROOT/'tables'
    queries=pd.read_csv(out/'queries.csv')
    selected=pd.read_csv(out/'donors.csv')
    donor_sets={};ancestor_sets={};sumrows=[];dur=[]
    data=Dataset();groups=data.train_batches+data.val_batches+data.batches(data.test);messages=[msg_rows(g) for g in groups]
    for q in queries.to_dict('records'):
        query=q['query']
        t=pd.read_csv(out/f'events_{query}.csv.gz',dtype={'path_count':str,'endpoint_paths':str,'neighbor_paths':str})
        donor_sets[query]=set(t.event)
        d=q['batch']-t.event_batch
        info=dict(query=query,split=q['split'],connected=len(t),within_h0_12=(d<=12).sum(),
                  min_ge10=(t.min_depth>=10).sum(),min_ge20=(t.min_depth>=20).sum(),min_ge50=(t.min_depth>=50).sum(),
                  max_ge100=(t.max_depth>=100).sum(),max_ge250=(t.max_depth>=250).sum(),
                  unchanged_between_commits=(d>t.max_depth).sum(),oldest_seconds=t.age.max(),median_seconds=t.age.median())
        sumrows.append(info)
        selected_q=selected[selected['query'].eq(query)].sort_values('ordinal')
        flags={int(e):1<<i for i,e in enumerate(selected_q.event)};affected={};by_donor=[set() for _ in flags];all_grus=set()
        with np.load(ROOT/f'traces/q{query}.npz') as tr:
            for b in range(q['batch']):
                rows=tr[f'i{b}'];ns,p,e,_=messages[b]
                all_grus.update((b,int(n)) for n in ns[rows])
                if not len(flags):continue
                changes=[]
                for n,v,ev in zip(ns[rows],p[rows],e[rows]):
                    bits=affected.get(int(n),0)|affected.get(int(v),0)|flags.get(int(ev),0)
                    if bits:changes.append((int(n),bits))
                for n,bits in changes:
                    affected[n]=bits
                    for i,s in enumerate(by_donor):
                        if bits&(1<<i):s.add((b,n))
        ancestor_sets[query]=all_grus
        if len(flags):
            assert [len(s) for s in by_donor]==selected_q.active_gru_rows.tolist()
            for ai,bi in itertools.combinations(range(len(by_donor)),2):
                x,y=by_donor[ai],by_donor[bi]
                dur.append(dict(query=query,split=q['split'],category_a=selected_q.iloc[ai].category,category_b=selected_q.iloc[bi].category,
                                event_a=selected_q.iloc[ai].event,event_b=selected_q.iloc[bi].event,
                                active_gru_union=len(x|y),active_gru_overlap=len(x&y),active_batch_union=len(set(k for k,n in x|y))))
    pd.DataFrame(sumrows).to_csv(out/'population_depth_coverage.csv',index=False)
    pd.DataFrame(dur).to_csv(out/'paired_cone_reuse.csv',index=False)
    overlap=[]
    for a,b in itertools.combinations(queries['query'],2):
        e,f=donor_sets[a],donor_sets[b];i,j=ancestor_sets[a],ancestor_sets[b]
        overlap.append(dict(query_a=a,query_b=b,shared_events=len(e&f),union_events=len(e|f),shared_committed_rows=len(i&j),union_committed_rows=len(i|j)))
    pd.DataFrame(overlap).to_csv(out/'population_overlap.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    distrib=pd.read_csv(out/'full_depth_distribution.csv.gz').merge(queries[['query','split']],on='query')
    for label,part in [('Original six',distrib[distrib.split.ne('test')]),('Four fresh queries',distrib[distrib.split.eq('test')])]:
        for ax,col,ttl in zip(axes,['min_depth','max_depth'],['Shortest route','Longest route']):
            counts=part.groupby(col).events.sum()
            survival=counts.iloc[::-1].cumsum().iloc[::-1]/counts.sum()
            ax.step(survival.index,survival,where='post',label=label)
            ax.set(xlabel='GRU updates on route',ylabel='Fraction of connected event/query cells ≥ depth',title=ttl,yscale='log')
            ax.grid(axis='y',alpha=.2)
    axes[1].legend(frameon=False);fig.tight_layout();(ROOT/'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT/'figures/full_depth_tails.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
