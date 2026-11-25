"""Non-selective audit of the fixed release on its original pruning links."""
from control4 import *
def one_case(job):
    rec,seed=job;ds=rec['dataset'];folder=OUT/f'runs/prune_recheck/{ds}_{rec["query"]}_{seed}'
    if (folder/'metrics.csv').exists():return pd.read_csv(folder/'metrics.csv').to_dict('records')
    folder.mkdir(exist_ok=True,parents=True)
    cfg=Config(**read('locks/freeze.json')['configs']['P4']);g=game(rec,seed)
    variants={'released':cfg,**{name:replace(cfg,**opts) for name,opts in read('locks/prune.json')['operations'] if replace(cfg,**opts)!=cfg}}
    selections={};traces={};records=[]
    for name,policy in variants.items():
        for k in K:
            before=g.counts();start=time.perf_counter();s,tr,aux,credits=solve(g,k,policy)
            trace_key=f'{name}.{k}';selections[trace_key]=s;traces[trace_key]=dict(trace=tr,signed=credits)
            records.append(dict(dataset=ds,query=rec['query'],seed=seed,method=name,k=k,worlds=int((g.counts()-before)[0]),backwards=int((g.counts()-before)[2]),select_s=time.perf_counter()-start))
    rr=add_withheld(g);keys=list(dict.fromkeys(tuple(s) for s in selections.values()));keep=g.evaluate(keys,rr);remove=g.evaluate(keys,rr,False)
    for r in records:
        ix=keys.index(tuple(selections[f'{r["method"]}.{r["k"]}']));r.update(index=ix,**stats(g.y,keep[ix],remove[ix]))
    save(folder/'trace.json',traces);np.savez_compressed(folder/'native.npz',sets=np.asarray([np.isin(range(g.n),s) for s in keys]),keep=keep,remove=remove,cols=g.cols,events=g.events,refs=g.refs,ids=g.ids,x=g.x,y=g.y)
    pd.DataFrame(records).to_csv(folder/'metrics.csv',index=False);return records
if __name__=='__main__':
    p.native.queries=p.wiki_index;p.assets();p.native.schedule();p.native.net_record(11)
    jobs=[(r,11 if r['dataset']=='wiki' else 0) for r in read('COHORT_MANIFEST.json') if r['split']=='prune']
    with ProcessPoolExecutor(max_workers=4) as ex:rows=sum(list(ex.map(one_case,jobs)),[])
    df=pd.DataFrame(rows);base=pd.read_csv(OUT/'tables/prune_all.csv');base=base[base.method=='full'];df=pd.concat([df,base],ignore_index=True);out=[]
    for m in set(df.method)-{'full','released'}:
        for b in ['full','released']:
            for ds in ['wiki','reddit']:
                for metric in ['panel','unseen','worlds','backwards']:
                    est=paired(df,b,m,ds,metric)
                    bound=est['upper'] if metric in ['panel','unseen'] else est['mean']
                    out.append(dict(candidate=m,base=b,dataset=ds,metric=metric,**est,passes=bound<={'panel':.001,'unseen':.002}.get(metric,0)+1e-12))
    table('prune_recheck.csv',out)
