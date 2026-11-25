"""Budget curves and prespecified retained-proposal audit at distinct development links."""
from bench6 import *
def budgetjob(r):
    ds=r['dataset'];sd=11 if ds=='wiki' else 0;g=game(r,sd,1152);results=[];sels=[]
    for k in [8,32]:
        for cap in [8,16,24,32,48,64]:
            for name,pol in [('panel',replace(TRIALS['A_empty_panel'],budget=cap,rounds=12)),('ordinary',replace(BASE,budget=cap,rounds=12)),('adaptive',replace(BASE,budget=cap,rounds=12,stop=True))]:
                t=time.perf_counter();prev=g.counts();ss,tr,aux,credit=solve(g,k,pol);co=g.counts()-prev
                results.append(dict(dataset=ds,query=r['query'],d=g.n,k=k,cap=cap,method=name,worlds=co[0],back=co[2],grad_rows=co[3],seconds=time.perf_counter()-t,trace_worlds=[v['worlds'] for v in tr]));sels.append(ss)
    yl,ym,vt=native_verify(g,sels)
    for i,rec in enumerate(results):rec.update(**c.stats(g.y,yl[i],ym[i]))
    return results
def signaljob(r):
    ds=r['dataset'];q=r['query'];sd=11 if ds=='wiki' else 0;rows=[]
    for d in [576,1152]:
        g=game(r,sd,d);rng=np.random.default_rng([6911,q,d]);indices=rng.choice(d,12,False);vals=g.y-g.evaluate([[i] for i in indices],[0],False).ravel()
        for i,val in zip(indices,vals):
            col=g.cols[i];rows.append(dict(dataset=ds,query=q,d=d,event=g.events[col//172],feature=col%172,effect=val,material=abs(val)>(.0001 if ds=='wiki' else .0005)))
    return rows
def main(phase):
    init();rr=[r for r in get('locks/cohorts.json') if r['split']==('dev' if phase=='budget' else 'test')]
    if phase!='budget':assert (ROOT/'locks/freeze.json').exists()
    with ProcessPoolExecutor(12) as ex:table(phase+'.csv',sum(ex.map(budgetjob if phase=='budget' else signaljob,rr),[]))
if __name__=='__main__':main(sys.argv[1])
