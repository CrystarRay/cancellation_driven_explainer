from p_core import *
EXP=ROOT.parent
import census
def run():
    d=native.dataset();groups,msg,*_=native.schedule()
    excluded=set(json.loads((H1/'locks/excluded_ids.json').read_text())['ids'])
    for p in [S4/'tables/queries.csv',S4/'tables/donors.csv',H1/'tables/queries.csv',H1/'tables/donors.csv',S3/'cohort.csv',S3/'fit_queries.csv',EXP/'agop_functional_geometry_s2/cohort.csv',F1/'cohort.csv']:
        t=pd.read_csv(p)
        for c in ('query','event','edge','source_message','destination_message','update_edge'):
            if c in t:excluded.update(t[c].dropna().astype(int))
    old=d.events[d.events.idx.isin(excluded)];links=set(zip(old.u,old.i))
    fitmax=max(pd.read_csv(S3/'fit_queries.csv').batch.max(),pd.read_csv(F1/'cohort.csv').query("split=='fit'").batch.max())
    rows=[]
    for i,w in enumerate(np.array_split(np.arange(fitmax+1,len(groups)),16)):
        b=int(w[len(w)//3])
        for u,v,t,e in zip(*groups[b]):
            if e not in excluded and (u,v) not in links and t>groups[b-1][2].max():
                rows.append(dict(query=int(e),source=int(u),destination=int(v),time=float(t),batch=b,split='dev' if i<4 else 'test',panel=i%4))
                excluded.add(e);links.add((u,v));break
    assert len(rows)==16
    pd.DataFrame(rows).to_csv(ROOT/'tables/queries.csv',index=False)
    census.ROOT=ROOT
    batch_of={int(e):i for i,g in enumerate(groups) for e in g[3]}; ts=d.events.set_index('idx').ts.to_dict();out=[]
    for q in rows:
        tab,_,_=census.census(q,groups,msg,native.finder(),batch_of,ts)
        tab=tab[~tab.event.isin(excluded)]
        subsets={'direct':tab[tab.route=='direct'],'mixed':tab[tab.route=='mixed']}
        for k,lo,hi in [('short',1,2),('medium',3,7),('long',8,10000)]:
            subsets[k]=tab[(tab.route=='recurrent') & tab.min_depth.between(lo,hi)]
        for cat in [('mixed','long'),('direct','medium'),('short','long'),('mixed','medium')][q['panel']]:
            t=subsets[cat].sort_values(['event_batch','event'],ascending=[False,True]).head(32).copy()
            if t.empty:raise ValueError((q,cat))
            t['updates']=[native.cone(q['query'],(int(e),))[-1] for e in t.event]
            t['endpoint']=[any(native.cone(q['query'],(int(e),))[1][2]) for e in t.event]
            z=t.sort_values(['updates','endpoint','event'],ascending=[True,False,True]).iloc[0]
            event=int(z.event);excluded.add(event)
            coords=np.random.default_rng([618920,event]).permutation(172)[:32].tolist()
            out.append(dict(query=q['query'],event=event,category=cat,route=z.route,depth=int(z.min_depth),max_depth=int(z.max_depth),batch=int(z.event_batch),updates=int(z.updates),endpoint=bool(z.endpoint),coordinates=json.dumps(coords),eligible=len(subsets[cat])))
        print(q['split'],q['query'],[(v['category'],v['updates']) for v in out[-2:]],flush=True)
    pd.DataFrame(out).to_csv(ROOT/'tables/donors.csv',index=False)
    write('locks/cohort.json',{f:sha(ROOT/f) for f in ['tables/queries.csv','tables/donors.csv']})
if __name__=='__main__':run()
