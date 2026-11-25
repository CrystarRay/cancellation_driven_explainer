"""Budgeted discrete historical subset search; optimization receives fitting references only."""
from base import *
from dataclasses import dataclass,replace,asdict
@dataclass(frozen=True)
class Config:
    panel:str='common'
    loss:str='worst'
    objective:str='keep'
    rounds:int=2
    feedback:bool=True
    diverse:bool=False
    refresh:str='never'
    stop:bool=False
    mask:bool=False
    groups:str='none'
    challenger:bool=False
    proxy:bool=False
    alternate_start:bool=True
BASE=Config()
CONFIG={
    'A_constrained':replace(BASE,objective='floor'),'A_suppression':replace(BASE,objective='remove'),
    'A_pareto':replace(BASE,objective='pareto'),'A_weight':replace(BASE,objective='weight'),
    'B_mean':replace(BASE,panel='one'),'B_average':replace(BASE,loss='average'),
    'B_conditional':replace(BASE,panel='conditional'),'B_diverse':replace(BASE,panel='diverse'),
    'B_hard':replace(BASE,panel='hard'),'B_proxy':replace(BASE,proxy=True),
    'B_random5':replace(BASE,panel='five'),'C_diverse':replace(BASE,diverse=True),
    'C_conditional':replace(BASE,refresh='conditional'),'C_three':replace(BASE,rounds=3),
    'D_mask':replace(BASE,mask=True,rounds=0),'D_hybrid':replace(BASE,mask=True,rounds=1),
    'E_pairs':replace(BASE,groups='pair'),'E_random':replace(BASE,groups='random'),
    'F_stop':replace(BASE,stop=True),'P_fixed40':replace(BASE,rounds=5)}
def choose_panel(g,c,mode):
    # Fitting-side indices only. The caller never passes evaluation reference values here.
    if mode=='one':return [0]
    if mode=='five':return list(range(5))
    if mode=='common':return [0,1,2]
    x=g.refs[:25,g.cols]
    if mode=='hard':return [0,*list(np.argsort(-abs(c[1:].sum(1)),kind='stable')[:2]+1)]
    if mode=='conditional':
        raw_features=raw(g.rec['dataset']);fit=raw_features[g.ids[1:25]]
        dst=np.zeros(len(fit))
        for j,e in enumerate(g.events):
            other=np.setdiff1d(np.arange(172),g.cols[g.cols//172==j]%172)
            dst+=np.square(fit[:,other]-raw_features[e,other]).sum(1)
        return [0,*list(np.argsort(dst,kind='stable')[:2]+1)]
    pick=[0]
    for _ in range(2):
        distance=np.min([np.linalg.norm(x-x[i],axis=1) for i in pick],axis=0);pick.append(int(distance.argmax()))
    return pick
def project(v,k):
    lo,hi=min(v)-1,max(v)
    for _ in range(45):
        mid=(lo+hi)/2
        if np.clip(v-mid,0,1).sum()>k:lo=mid
        else:hi=mid
    return np.clip(v-hi,0,1)
def continuous(g,k,r,seed=0):
    m=project(np.random.default_rng(seed).normal(k/g.n,.015,g.n),k);loss=[]
    for _ in range(3):
        v=g.refs[r].copy();v[:,g.cols]+=m*g.dx[r][:,g.cols];y=g.value(v)
        sl=g.grad(v)[:,g.cols]*g.dx[r][:,g.cols];j=np.argmax(abs(y-g.y))
        d=sl[j]*np.sign(y[j]-g.y);m=project(m-.35*d/(np.linalg.norm(d)+1e-12),k)
        loss.append(float(max(abs(y-g.y))))
    v=g.refs[r].copy();v[:,g.cols]+=m*g.dx[r][:,g.cols]
    return top(m,k),dict(soft=m.tolist(),loss=loss,final_soft=float(max(abs(g.value(v)-g.y))))
def loss(e,mode):return np.mean(abs(e),axis=0) if mode=='average' else np.max(abs(e),axis=0)
def key(er,supp,floor,objective):
    short=np.maximum(floor-supp,0)
    if objective in ('floor','pareto'):return np.lexsort((er,short))
    if objective=='remove':return np.argsort(-supp,kind='stable')
    if objective=='weight':er=er-supp
    return np.argsort(er,kind='stable')
def propose(g,k,c,target,cfg,rr,tau):
    """c holds factual gradients times displacements for the available fit bank."""
    rng=np.random.default_rng(int(g.fn.query)+k);cc=c[rr];sign=1 if g.y>=0 else -1
    cs=top(abs(cc[0]),k);info={};seen=set();trace=[]
    init=descend(cs,cc,target)
    if cfg.proxy:
        init=descend(cs,c,c.sum(1))
    if cfg.mask:init,info['mask']=continuous(g,k,rr)
    if not cfg.alternate_start:init=greedy(cc,target,k)
    if set(cs)==set(init):
        init=np.sort(cs.copy());init[-1]=np.setdiff1d(np.arange(g.n),cs)[0]
    bank=[cs,init] if not(cfg.mask and cfg.rounds==0) else [init]
    measured_remove=cfg.objective!='keep'
    best=None;bestkey=None;pred=None
    for stage in range(cfg.rounds+1):
        yl=g.evaluate(bank,rr);rm=g.y-g.evaluate(bank,rr,False) if measured_remove else None
        for h,(s,y) in enumerate(zip(bank,yl)):
            s=np.sort(s);seen.add(tuple(s));res=g.y-y;er=float(loss(res,cfg.loss))
            sup=float(min(sign*rm[h])) if measured_remove else 0.
            item=(max(0.,tau-sup),er) if cfg.objective in ('floor','pareto') else ((-sup,) if cfg.objective=='remove' else (er-sup if cfg.objective=='weight' else er,))
            improved=bestkey is None or item<bestkey
            tr=dict(stage=stage,kind=('magnitude' if h==0 else 'initializer') if stage==0 else ('preferred' if h==0 else 'alternative'),mask=s.tolist(),retained=y.tolist(),suppression=sup,improved=improved)
            if rm is not None:tr['removed_logits']=(g.y-rm[h]).tolist()
            trace.append(tr)
            if improved:best,bestkey,base_res,base_rm=s,item,res,rm[h] if measured_remove else None
        if stage==cfg.rounds:break
        if cfg.stop and max(abs(base_res))<(.001 if g.rec['dataset']=='wiki' else .003):break
        _,drop,add=exchanges(best,g.n)
        slope=cc
        # The discrepancy between local linear retained logits and replay drives refresh.
        drift=max(abs(base_res-(target-cc[:,best].sum(1))))
        if cfg.refresh=='always' or (cfg.refresh=='conditional' and drift>.5*max(abs(base_res))):
            slope=g.grad(g.points([best],rr))[:,g.cols]*g.dx[rr][:,g.cols]
            info['refreshes']=info.get('refreshes',0)+1
        residual=base_res if cfg.feedback else target-cc[:,best].sum(1)
        change=slope[:,add]-slope[:,drop];er=loss(residual[:,None]-change,cfg.loss)
        if cfg.proxy:
            predicted=c.sum(1)-c[:,best].sum(1)
            er=np.maximum(er,np.quantile(abs(predicted[:,None]+c[:,drop]-c[:,add]),.9,axis=0))
        sup=np.min(sign*(base_rm[:,None]+change),axis=0) if measured_remove else np.zeros(len(er))
        order=key(er,sup,tau,cfg.objective)
        if cfg.objective=='pareto':
            # Second proposal is the highest suppression among the nondominated exchanges.
            order=list(order);order.insert(1,int(np.argmax(sup)))
        if cfg.challenger:
            # Keep the first local proposal. Spend the second replay on a donor-robust
            # alternative among moves whose panel forecast is practically indistinguishable.
            residual_fit=c.sum(1)-c[:,best].sum(1)
            risk=np.mean(abs(residual_fit[:,None]+c[:,drop]-c[:,add]),axis=0)
            margin=.001 if g.rec['dataset']=='wiki' else .003
            admissible=np.flatnonzero(er<=er[order[0]]+margin)
            alt=admissible[np.argsort(risk[admissible],kind='stable')]
            order=list(order[:1])+list(alt)+list(order)
        bank=[]
        for j in order:
            s=tuple(sorted((set(best)-{drop[j]})|{add[j]}))
            if s in seen:continue
            if cfg.diverse and bank and (drop[j]==d0 or add[j]==a0):continue
            bank.append(np.array(s));seen.add(s);d0,a0=drop[j],add[j]
            if len(bank)==2:break
        if cfg.groups!='none' and len(bank)>1:
            # Disjoint two-for-two move for the second probe; recompute both single-swap predictions.
            js=rng.permutation(len(er)) if cfg.groups=='random' else order
            first=order[0];second=next(j for j in js if drop[j]!=drop[first] and add[j]!=add[first])
            group=tuple(sorted((set(best)-{drop[first],drop[second]})|{add[first],add[second]}))
            if group not in seen:bank[1]=np.array(group);seen.add(group)
        if not bank:break
    return best,trace,info
def solve(g,k,cfg,tau):
    grad=g.grad(g.x[None])[0];c=g.dx[:25,g.cols]*grad[g.cols];rr=choose_panel(g,c,cfg.panel)
    target=g.y-g.value(g.refs[rr]);sel,trace,info=propose(g,k,c,target,cfg,rr,tau)
    return sel,trace,dict(**info,panel=rr),c[0]
