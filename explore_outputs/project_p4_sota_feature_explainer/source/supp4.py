"""Development diagnostics using frozen algorithms with no access to confirmation."""
from runner4 import *
def extra(job):
    rec,seed=job;ds=rec['dataset'];g=game(rec,seed);folder=OUT/f"runs/allocation/{ds}_{g.fn.query}";folder.mkdir(parents=True,exist_ok=True)
    tr={};sels={};rows=[];audit=[]
    a=credit(g,'ig');truth=g.y-g.value(g.refs[:1])[0]
    qig=dict(dataset=ds,query=g.fn.query,completeness=abs(a.sum()-truth),target=truth)
    if ds=='wiki':audit=c3.checks.depth(rec)
    for k in K:
        t=time.perf_counter();before=g.counts();s,trace,_,_=solve(g,k,replace(BASE,rounds=3))
        for j in [1,2,3]:
            sub=[v for v in trace if v['stage']<=j];w=sub[sub[-1]['winner']];sels[k,j]=w['selected']
            rows.append(dict(dataset=ds,query=g.fn.query,k=k,rounds=j,worlds=sub[-1]['worlds'],priority=min(v['error'] for v in trace if v['stage']==0)))
        tr[k]=trace
    rr=add_withheld(g);ss=list(sels.values());yl=g.evaluate(ss,rr);yr=g.evaluate(ss,rr,False)
    for row,keep,rem in zip(rows,yl,yr):row.update(**stats(g.y,keep,rem))
    save(folder/'data.json',dict(traces=tr,rows=rows,ig=qig,depth=audit));return rows,qig,audit
if __name__=='__main__':
    jobs=[(r,11 if r['dataset']=='wiki' else 0) for r in read('COHORT_MANIFEST.json') if r['split']=='dev'];p.native.queries=p.wiki_index;p.assets();p.native.schedule();p.native.net_record(11)
    with ProcessPoolExecutor(max_workers=8) as ex:results=list(ex.map(extra,jobs))
    df=pd.DataFrame(sum([r[0] for r in results],[]));out=[]
    for (ds,k),g in df.groupby(['dataset','k']):
        qs=g.drop_duplicates('query').sort_values('priority')['query']
        for pol,depth in [('fixed',[2]*4),('adaptive',[1,1,3,3]),('random',np.random.default_rng(k).permutation([1,1,3,3]))]:
            for q,j in zip(qs,depth):out.append(dict(policy=pol,**g[(g['query']==q)&(g.rounds==j)].iloc[0].to_dict()))
    table('allocation.csv',out);table('ig_validation.csv',[r[1] for r in results]);table('depths.csv',sum([r[2] for r in results],[]))
