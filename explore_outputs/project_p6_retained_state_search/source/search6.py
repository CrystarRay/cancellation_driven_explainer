"""Bounded original-feature search; all proposal evaluation goes through the native history."""
from dataclasses import dataclass, replace, asdict
from common6 import p,np,torch

@dataclass(frozen=True)
class Policy:
    origin:str='factual'       # factual, empty_mean or empty_panel
    target:str='linear'       # linear total or measured empty keep
    start:str='signed'        # signed, magnitude or constructive
    calibration:str='none'    # secant or ridge
    refresh:str='never'
    moves:str='single'        # single, double, random, trust
    portfolio:bool=False
    beam:bool=False
    stop:bool=False
    exchange_origin:str='initial'
    only_primary:bool=False
    anchor:bool=True
    rounds:int=2
    budget:int=19

BASE=Policy()
TRIALS={
 'A_magnitude':replace(BASE,start='magnitude'), 'A_signed':BASE,
 'A_target':replace(BASE,target='native'), 'A_construct':replace(BASE,target='native',start='constructive'),
 'A_empty_mean':replace(BASE,origin='empty_mean',target='native'),
 'A_empty_panel':replace(BASE,origin='empty_panel',target='native'),
 'B_secant':replace(BASE,calibration='secant'), 'B_ridge':replace(BASE,calibration='ridge'),
 'B_static':replace(BASE,anchor=False),
 'B_current':replace(BASE,refresh='once',budget=25),
 'C_always':replace(BASE,refresh='always',budget=25),'C_drift':replace(BASE,refresh='drift',budget=25),
 'C_cost':replace(BASE,refresh='cost',budget=25),'C_disagree':replace(BASE,refresh='disagree',budget=25),
 'D_trust':replace(BASE,moves='trust'),'D_double':replace(BASE,moves='double'),'D_random':replace(BASE,moves='random'),
 'E_portfolio':replace(BASE,portfolio=True),'E_beam':replace(BASE,portfolio=True,beam=True),
 'F_stop':replace(BASE,stop=True),'F_adaptive':replace(BASE,rounds=3,budget=19,stop=True),
}
def derivative(g,values):
    """Reuse the exact differentiated native forward for both its intercept and slope."""
    x=torch.from_numpy(np.ascontiguousarray(values,dtype=float)).requires_grad_()
    y=g.fn(x);grad=torch.autograd.grad(y.sum(),x)[0]
    g.rows+=len(x);g.calls+=1;g.reverse+=1;g.grows+=len(x)
    return y.detach().numpy(),grad.detach().numpy()[:,g.cols]

def canonical_set(indices):return tuple(sorted(int(i) for i in indices))
def meanloss(r):return np.abs(r).mean(axis=-1)

def solve(g,k,policy):
    if len(g.refs)!=25 or not 0<k<g.n or policy.budget<7:
        raise ValueError('A fitting-only game, 0 < k < d, and at least seven worlds are required.')
    rr=[0,1,2];start_counts=g.counts().copy();trace=[];seen={};rng=np.random.default_rng([66833,g.fn.query,g.n,k])
    dx=g.dx[:3,g.cols];empty=None
    if policy.origin=='factual':
        _,grad=derivative(g,g.x[None])
        if policy.target=='native':empty=g.value(g.refs[:3])
    elif policy.origin=='ig3':
        nodes,weights=np.polynomial.legendre.leggauss(3)
        path=g.refs[0]+(nodes[:,None]+1)*g.dx[0]/2
        _,path_grad=derivative(g,path);grad=(weights@path_grad/2)[None,:]
    elif policy.origin=='empty_panel':
        empty,grad=derivative(g,g.refs[:3])
    elif policy.origin=='empty_mean':
        v,grad=derivative(g,g.refs[:1]);empty=np.r_[v,g.value(g.refs[1:3])]
    else:raise ValueError(policy.origin)
    slopes=grad*dx;credit=slopes[0].copy()
    target=g.y-empty if empty is not None else slopes.sum(1)
    mag=p.top(abs(credit),k)
    if policy.start=='signed':initial=p.descend(mag,slopes,target)
    elif policy.start=='constructive':initial=p.greedy(slopes,target,k)
    else:initial=mag
    def remaining():return int(policy.budget-(g.counts()-start_counts)[0])
    def best():return min(seen,key=lambda z:meanloss(seen[z]))
    def evaluate(proposals,stage):
        batch={};lim=remaining()//3
        for indices,kind,pred,parent in proposals:
            key=canonical_set(indices)
            if len(batch)>=lim:break
            if key not in seen and key not in batch:batch[key]=(kind,pred,parent)
        if not batch:return []
        ys=g.evaluate(list(batch),rr);rows=[]
        for (key,(kind,pred,parent)),y in zip(batch.items(),ys):
            r=y-g.y;seen[key]=r
            row=dict(stage=stage,selected=key,kind=kind,residual=r,keep=y,predicted=pred,error=float(meanloss(r)),parent=parent,worlds=int((g.counts()-start_counts)[0]))
            trace.append(row);rows.append(row)
        return rows
    starts=[(initial,'primary'),(mag,'magnitude')]
    if policy.only_primary:starts=starts[:1]
    if policy.portfolio:starts+=[(p.greedy(slopes,target,k),'portfolio')]
    evaluate([(z,kind,slopes[:,z].sum(1)-target,None) for z,kind in starts],0)
    history=[];gain=np.ones(3);cur=slopes.copy();refreshed=False;ratio=1.;radius=np.inf
    if policy.exchange_origin=='factual' and remaining()>=4:
        _,vg=derivative(g,g.x[None]);cur=vg*dx
    elif policy.exchange_origin=='empty_panel' and remaining()>=6:
        _,vg=derivative(g,g.refs[:3]);cur=vg*dx
    for step in range(1,policy.rounds+1):
        if remaining()<3:break
        incumbent=best();r0=seen[incumbent];loss=meanloss(r0);z=np.array(incumbent)
        threshold=.0041993 if g.rec['dataset']=='wiki' else .0101041
        if policy.stop and (loss<=threshold or (step>=3 and ratio<=.05)):break
        drift=meanloss(r0-(slopes[:,z].sum(1)-target))
        disagreement=np.mean(np.sign(r0)!=np.sign(np.mean(r0)))
        refresh=(policy.refresh=='always' or not refreshed and (policy.refresh=='once' or
                 policy.refresh=='drift' and drift>max(threshold,loss/2) or
                 policy.refresh=='disagree' and disagreement>=1/3 or
                 policy.refresh=='cost' and step>1 and ratio<.5 and loss>threshold))
        if refresh and remaining()>=6:
            _,current=derivative(g,g.points([incumbent],rr));cur=current*dx;refreshed=True
        order=sorted(seen,key=lambda key:float(meanloss(seen[key])))
        parents=order[:2] if policy.beam else [incumbent];proposals=[];reserved=set()
        for parent in parents:
            inc=np.array(parent);_,drop,add=p.exchanges(inc,g.n);anchor=seen[parent] if policy.anchor else slopes[:,inc].sum(1)-target
            local=cur*gain[:,None] if policy.calibration=='secant' else cur
            if policy.calibration=='ridge' and history:
                # Fit residual changes in the span of measured swap indicators.
                X=np.stack([u[0] for u in history]);Y=np.stack([u[1] for u in history])
                local=local+(X.T@np.linalg.solve(X@X.T+2*np.eye(len(X)),Y)).T
            delta=(local[:,add]-local[:,drop]).T;est=anchor+delta;losses=meanloss(est)
            if policy.moves=='trust' and np.isfinite(radius):
                large=np.abs(delta).mean(1)>radius
                if (~large).any():losses[large]=np.inf
            orderidx=rng.permutation(len(drop)) if policy.moves=='random' else np.argsort(losses,kind='stable')
            opts=[]
            for j in orderidx:
                if not np.isfinite(losses[j]):continue
                key=canonical_set((set(parent)-{drop[j]})|{add[j]})
                if key not in seen and key not in reserved:opts.append((key,'single',est[j],parent))
                if len(opts)>=8:break
            if policy.moves=='double' or policy.moves=='trust' and step>1 and ratio>.65:
                # Combine complementary measured-residual edit directions from a bounded shortlist.
                shortlist=np.unique(np.r_[orderidx[:32],np.linspace(0,len(drop)-1,min(24,len(drop)),dtype=int)])
                for pos,i in enumerate(shortlist):
                    js=shortlist[pos+1:];js=js[(drop[js]!=drop[i])&(add[js]!=add[i])]
                    if not len(js):continue
                    j=js[np.argmin(meanloss(anchor+delta[i]+delta[js]))]
                    key=canonical_set((set(parent)-{drop[i],drop[j]})|{add[i],add[j]})
                    if key not in seen and key not in reserved:opts.append((key,'double',anchor+delta[i]+delta[j],parent))
                opts.sort(key=lambda o:float(meanloss(o[2])))
            for o in opts:
                if o[0] not in reserved:proposals.append(o);reserved.add(o[0])
                if len(proposals)>=(1 if policy.beam and parent==parents[0] and len(parents)>1 else 2):break
        # Spend remaining capacity on a final proposal only within the locked round schedule.
        rows=evaluate(proposals[:2],step)
        if not rows:break
        num=np.zeros(3);den=np.zeros(3)
        for row in rows:
            par=row['parent'];x=np.zeros(g.n);x[list(row['selected'])]=1;x[list(par)]-=1
            actual=row['residual']-seen[par];forecast=cur@x
            num+=forecast*actual;den+=forecast**2;history.append((x,actual-forecast))
            predicted_gain=meanloss(seen[par])-meanloss(row['predicted'])
            realized=meanloss(seen[par])-row['error']
            row['ratio']=float(realized/predicted_gain) if predicted_gain>1e-9 else None
            row['refreshed']=refresh and refreshed;row['secant_gain']=gain.copy()
        ratio=next((v['ratio'] for v in sorted(rows,key=lambda z:z['error']) if v['ratio'] is not None),0.)
        if policy.moves=='trust':
            magnitude=max(float(np.mean(abs(v['predicted']-seen[v['parent']]))) for v in rows)
            radius=max(threshold,magnitude*(.5 if ratio<.25 else 2.))
        gain=np.clip((num+1e-5)/(den+1e-5),0,2)
    answer=best();assert len(answer)==k and remaining()>=0
    return np.array(answer),trace,dict(origin=policy.origin,target=target),credit
