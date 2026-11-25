from common6 import *
from scipy.stats import rankdata
from itertools import combinations
def one(job):
    r,d=job;ds=r['dataset'];sd=11 if ds=='wiki' else 0;g=game(r,sd,d);rows=[];ex=[]
    slopes=g.grad(g.x[None])[0,g.cols]*g.dx[:3,g.cols];target=g.y-g.value(g.refs[:3]);rng=np.random.default_rng([612,g.fn.query,d])
    for k in [8,32]:
        mag=p.top(abs(slopes[0]),k);bank=s.bank_start(g.grad(g.x[None])[0,g.cols]*g.dx[:,g.cols],k)
        starts=[mag,bank,p.descend(mag,slopes,slopes.sum(1)),p.descend(mag,slopes,target),p.greedy(slopes,target,k)]
        yy=g.evaluate(starts,[0,1,2]);inc=np.array(starts[2]);anchor=yy[2];t=time.perf_counter();cur=g.grad(g.points([inc],[0,1,2]))[:,g.cols]*g.dx[:3,g.cols];bt=time.perf_counter()-t
        other=np.setdiff1d(np.arange(d),inc);_,aa,cc=p.exchanges(inc,d);pred=(slopes[:,cc]-slopes[:,aa]).T
        best=np.argsort(np.abs(anchor-g.y+pred).mean(1))[:12];ix=np.r_[best,rng.choice(np.setdiff1d(np.arange(len(aa)),best),36,False)];a=aa[ix];c1=cc[ix];sets=[sorted(set(inc)-{i}|{j}) for i,j in zip(a,c1)]
        delta=g.evaluate(sets,[0,1,2])-anchor;fp=pred[ix];cp=(cur[:,c1]-cur[:,a]).T
        train=np.arange(len(ix))%3==0;sec=(np.sum(fp[train]*delta[train],0)+1e-5)/(np.sum(fp[train]**2,0)+1e-5)
        X=np.eye(d)[c1]-np.eye(d)[a];coef=X[train].T@np.linalg.solve(X[train]@X[train].T+np.eye(sum(train)),delta[train]-fp[train])
        evals=~train;truth=abs(anchor-g.y+delta[evals]).mean(1)
        for m,pre,level in [('factual_static',fp,g.y-target+slopes[:,inc].sum(1)),('residual',fp,anchor),('current',cp,anchor),('secant',fp*sec,anchor),('ridge',fp+X@coef,anchor)]:
            f=pre[evals];loss=abs(level-g.y+f).mean(1);rank=np.corrcoef(rankdata(loss),rankdata(truth))[0,1] if np.ptp(loss)*np.ptp(truth)>0 else np.nan
            rows.append(dict(dataset=ds,query=g.fn.query,d=d,k=k,method=m,mae=abs(f-delta[evals]).mean(),bias=(f-delta[evals]).mean(),sign=(np.sign(f)==np.sign(delta[evals])).mean(),rank=rank,top1=int(loss.argmin()==truth.argmin()),top_gain=abs(anchor-g.y).mean()-truth[loss.argmin()],best_observed=truth.min(),current_grad_s=bt,displacement=np.linalg.norm(g.dx[:3,g.cols],axis=1).mean(),events=len(g.events)))
        for i,start in enumerate(starts):ex.append(dict(dataset=ds,query=g.fn.query,d=d,k=k,method=['magnitude','bank','signed','empty_target','signed_greedy'][i],initial=abs(yy[i]-g.y).mean(),selected=start,keep=yy[i]))
        np.savez_compressed(ROOT/f'tables/proposals_{ds}_{g.fn.query}_{d}_{k}.npz',inc=inc,anchor=anchor,drop=a,add=c1,factual=fp,current=cp,actual=delta,secant=sec,fit=train,cols=g.cols,events=g.events)
    return rows,ex
def main():
    assert 'G0' in get('RESEARCH_STATE.json');init();jobs=[(r,d) for r in get('locks/cohorts.json') if r['split']=='dev' for d in [72,288,576,1152]]
    with ProcessPoolExecutor(18) as pool:results=list(pool.map(one,jobs))
    table('diagnosis.csv',sum((x for x,_ in results),[]));put('tables/initial.json',sum((x for _,x in results),[]))
    node('G1','ADVANCE','Identical held-out swaps evaluated using factual, current, secant and ridge forecasts. Initial native losses retained separately.',['tables/diagnosis.csv','tables/initial.json'])
if __name__=='__main__':main()
