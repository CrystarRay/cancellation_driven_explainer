"""Pinned author solver with the qualified fixed-time, fixed-topology native valuation."""
from common_b import *
pub=p.s4.published
class Capacity(Exception):pass
class BinaryOracle:
    def __init__(self,g,ri,cap):
        self.g=g;self.x=g.x;self.r=g.refs[ri];self.cols=g.cols;self.cap=cap
        self.cache={};self.requests=0;self.used=0
    def val(self,x):
        x=np.atleast_2d(x);self.requests+=len(x)
        v=x[:,self.cols];is_fact=v==self.x[self.cols]
        assert np.all(is_fact|(v==self.r[self.cols]))
        keys=[row.tobytes() for row in np.packbits(is_fact,axis=1)];indices={}
        for i,key in enumerate(keys):
            if key not in self.cache:indices.setdefault(key,i)
        room=self.cap-self.used;items=list(indices.items())[:room]
        if items:
            new=self.g.value(x[[i for _,i in items]])
            self.used+=len(new);self.cache.update((key,y) for (key,_),y in zip(items,new))
        if len(items)<len(indices):raise Capacity()
        return np.asarray([self.cache[key] for key in keys])
def author(g,outer=8,inner=192,cap=32768,seed=58213,ri=0):
    before=g.counts();start=time.perf_counter();op=BinaryOracle(g,ri,cap)
    val=pub.Valuation(op,g.x,g.refs[ri],g.events);funcs,wrapper,code=pub.author_components()
    class InnerBudget(wrapper):
        def __call__(self,X,**kw):return super().__call__(X,nsamples=inner,**kw)
    env={**funcs,'KernelExplainerWithNsamples':InnerBudget};exec(code,env)
    sg=pub.SimpleNamespace(get_events=lambda:val.events)
    ref={e:torch.from_numpy(np.r_[1.,1.,row]) for e,row in zip(val.events,g.refs[ri].reshape(-1,172))}
    parts=[];done=True
    try:
        for i,e in enumerate(val.events):
            np.random.seed(np.random.SeedSequence([seed,g.fn.query,i]).generate_state(1)[0])
            a=env['explain_event_monte_carlo'](val,0,0,1.,int(e),sg,sg,ref,True,outer).values[0]
            assert np.all(a[:2]==0) and np.isfinite(a).all()
            parts.append(a[2:])
    except Capacity:done=False
    return (np.concatenate(parts)[g.cols] if done else None),g.counts()-before,time.perf_counter()-start,dict(outer=outer,inner=inner,cap=cap,complete=done,completed_events=len(parts),event_count=len(val.events),requests=op.requests,worlds=op.used,cache_key_bytes=(g.n+7)//8)
def permutation(g,ri,n=4):
    rng=np.random.default_rng([5519,g.fn.query,g.n,ri]);start=time.perf_counter();before=g.counts();out=[]
    for step in range(n):
        order=np.concatenate([rng.permutation(np.flatnonzero(g.cols//172==e)) for e in rng.permutation(len(g.events))])
        v=g.refs[ri].copy();prev=g.value(v[None])[0];live=order[g.dx[ri,g.cols[order]]!=0];credit=np.zeros(g.n)
        for a in range(0,len(live),12):
            js=live[a:a+12];points=[]
            for j in js:v[g.cols[j]]=g.x[g.cols[j]];points.append(v.copy())
            y=g.value(np.asarray(points));credit[js]=np.diff(np.r_[prev,y]);prev=y[-1]
        assert abs(prev-g.y)<(2e-8 if g.rec['dataset']=='wiki' else 2e-5)
        out.append((credit,g.counts()-before,time.perf_counter()-start))
    return out
