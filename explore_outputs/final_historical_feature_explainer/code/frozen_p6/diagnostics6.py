from bench6 import *
from itertools import combinations
def exact(job):
    r=job;ds=r['dataset'];sd=11 if ds=='wiki' else 0;orig=pools()[ds,r['query']]['72']
    cols=np.array(orig['cols']).reshape(3,24);pool=dict(events=orig['events'],cols=np.r_[cols[0,:3],cols[1,:3],cols[2,:2]].tolist())
    g=game(r,sd,8,pool);rows=[];output=[]
    for k in [2,4]:
        sets=list(combinations(range(8),k));before=g.counts();t=time.perf_counter();y=g.evaluate(sets,[0,1,2]);err=abs(y-g.y).mean(1);opt=sets[err.argmin()]
        output.append(dict(k=k,sets=sets,keep=y,opt=opt,y=g.y,cost=g.counts()-before,seconds=time.perf_counter()-t))
        for name in ['P2','P4','ordinary','A_empty_panel','D_trust','E_portfolio','E_beam','D_double','A_empty_mean','B_secant']:
            before=g.counts();z=(solve(g,k,TRIALS[name]) if name in TRIALS else acquire(g,k,name))[0];idx=sets.index(canonical_set(z))
            near=[i for i,s0 in enumerate(sets) if len(set(z)-set(s0))==1]
            rows.append(dict(dataset=ds,query=r['query'],k=k,method=name,error=err[idx],optimum=err.min(),regret=err[idx]-err.min(),worlds=int((g.counts()-before)[0]),improving_neighbors=int((err[near]<err[idx]-1e-10).sum()),opt_worlds=len(sets)*3))
    put(f'tables/exact_{ds}_{r["query"]}.json',dict(cols=g.cols,events=g.events,games=output))
    return rows
def owen_init(r):
    ds=r['dataset'];sd=11 if ds=='wiki' else 0;g=game(r,sd,72);rows=[];v,cnt,sec=competitors5.author(g,0);assert v is not None
    for k in [8,32]:
        for name,score in [('owen',v),('gradient',b.credit(g,'gradient'))]:
            start=p.top(abs(score),k);initial=abs(g.evaluate([start],[0,1,2])[0]-g.y).mean()
            before=g.counts();sel,trace,_,_=s.solve(g,k,s.BASE,initial=score)
            rows.append(dict(dataset=ds,query=r['query'],d=72,k=k,method=name,acquisition=int(cnt[0]) if name=='owen' else 1,initial=initial,search_worlds=int((g.counts()-before)[0]),panel=abs(g.evaluate([sel],[0,1,2])[0]-g.y).mean()))
    return rows
def main():
    init();rr=[r for r in get('locks/cohorts.json') if r['split']=='dev']
    with ProcessPoolExecutor(8) as ex:
        table('exact.csv',sum(ex.map(exact,rr),[]));table('owen_initial.csv',sum(ex.map(owen_init,[next(r for r in rr if r['dataset']==ds) for ds in DS]),[]))
if __name__=='__main__':main()
