"""Residual-anchored sparse historical feature selection."""
from core4 import *
from scipy.spatial import cKDTree
@dataclass(frozen=True)
class Config:
    move:str='single'
    calibrate:bool=True
    refresh:str='never'
    risk:str='mean'
    panel:str='common'
    rounds:int=2
    probes:int=2
    start:str='linear'
    stop:bool=False
    refs:int=3
    target:bool=True
    verify_start:bool=True

BASE=Config()
TRIALS={'control':BASE,'A_double':replace(BASE,move='double'),'A_beam':replace(BASE,move='beam'),
        'A_adapt':replace(BASE,move='adaptive'),'B_static':replace(BASE,calibrate=False),
        'B_current':replace(BASE,refresh='always'),'B_ridge':replace(BASE,move='ridge'),
        'B_trust':replace(BASE,move='trust'),'B_uncertainty':replace(BASE,move='uncertain'),
        'C_project':replace(BASE,start='mask',rounds=0),'C_prox':replace(BASE,start='prox',rounds=0),
        'C_seed2':replace(BASE,start='mask2',rounds=0),'C_hybrid':replace(BASE,start='mask',rounds=1),
        'D_worst':replace(BASE,risk='max'),'D_tail':replace(BASE,risk='tail'),
        **{'D_'+v:replace(BASE,panel=v) for v in ['conditional','diverse','hard','random']},
        'D_meanonly':replace(BASE,refs=1),'E_stop':replace(BASE,stop=True),'E_short':replace(BASE,rounds=1)}
TRIALS.update(D_bank=replace(BASE,start='bank'),E_fast=replace(BASE,start='bank',rounds=0,probes=1,target=False,verify_start=False))
def bank_start(cs,k):
    # Minimize empirical linearized omitted risk across diverse fitting rows.
    # A cost-free anchor in this surrogate is zero discrepancy at the factual endpoint.
    target=cs.sum(1);s=p.top(np.sqrt(np.mean(cs**2,axis=0)),k)
    for _ in range(10):
        _,drop,add=p.exchanges(s,cs.shape[1]);r=target-cs[:,s].sum(1)
        cost=np.abs(r[:,None]+cs[:,drop]-cs[:,add]).mean(0);ix=cost.argmin()
        if cost[ix]>=np.mean(abs(r))-1e-12:break
        s=np.array(sorted((set(s)-{drop[ix]})|{add[ix]}))
    return s
def risk(x,mode):
    v=abs(x)
    if mode=='max':return v.max(axis=-1)
    if mode=='tail':
        a=np.sort(v,axis=-1)[...,::-1];n=a.shape[-1]/2;i=int(n)
        return (a[...,:i].sum(axis=-1)+(n-i)*a[...,min(i,a.shape[-1]-1)])/n
    return v.mean(axis=-1)
def maskstart(g,k,rr,mode):
    m=old.project(np.random.default_rng(1+int(mode=='mask2')).normal(k/g.n,.02,g.n),k);tr=[]
    for _ in range(3):
        x=g.refs[rr].copy();dx=g.dx[rr][:,g.cols];x[:,g.cols]+=dx*m
        y=g.value(x);slope=g.grad(x)[:,g.cols]*dx
        grad=np.mean(np.sign(y-g.y)[:,None]*slope,axis=0)
        v=m-.4*grad/(np.linalg.norm(grad)+1e-14)
        if mode=='prox':v+=.04*(2*m-1)
        m=old.project(v,k);tr.append(abs(y-g.y).mean())
    x=g.refs[rr].copy();x[:,g.cols]+=m*g.dx[rr][:,g.cols]
    return p.top(m,k),dict(mask=m,loss=tr,continuous=abs(g.value(x)-g.y).mean(),iterations=3)
def pair_proposals(slope,residual,selected,rest):
    """Nearest pair of additions for each pair of deletions under mean absolute linear residual."""
    drops=np.array(list(combinations(selected,2)));adds=np.array(list(combinations(rest,2)))
    if len(drops)==0 or len(adds)==0:return []
    a=slope[:,adds].sum(2).T;target=residual+slope[:,drops].sum(2).T
    dist,ix=cKDTree(a).query(target,k=min(3,len(adds)),p=1)
    dist=dist.reshape(len(drops),-1);ix=ix.reshape(len(drops),-1)
    out=[]
    for n in np.argsort(dist,axis=None,kind='stable')[:12]:
        i,j=np.unravel_index(n,dist.shape);add=adds[ix[i,j]];drop=drops[i]
        out.append((tuple(sorted((set(selected)-set(drop))|set(add))),target[i]-a[ix[i,j]],'double'))
    return out
def solve(g,k,cfg,initial=None,slopes=None):
    if len(g.refs)!=25:raise ValueError('Selection may only access the fitting bank')
    tick=g.counts().copy();rng=np.random.default_rng([447,g.fn.query,k]);rr=([0,*rng.choice(np.arange(1,25),2,False).tolist()] if cfg.panel=='random' else None)
    grad=g.grad(g.x[None])[0][g.cols] if slopes is None else None
    cs=grad*g.dx[:,g.cols] if grad is not None else slopes
    rr=(rr or old.choose_panel(g,cs,cfg.panel))[:cfg.refs];c=cs[rr];targ=g.y-g.value(g.refs[rr]) if cfg.target else c.sum(1)
    merit=risk;aux={'panel':rr};mag=p.top(abs(cs[0] if initial is None else initial),k)
    start=p.descend(mag,c,targ)
    if cfg.start=='bank':start=bank_start(cs,k)
    if cfg.rounds==0 and cfg.probes==1 and not cfg.verify_start:return np.sort(start),[],aux,cs[0]
    if cfg.start in ('mask','prox','mask2'):start,aux['mask']=maskstart(g,k,rr,cfg.start)
    elif cfg.start=='robust':
        v=np.sqrt(np.mean(cs**2,axis=0));start=p.descend(p.top(v,k),c,targ)
    probes=[(tuple(sorted(start)),targ-c[:,start].sum(1),'initializer')]
    if cfg.probes>1 and cfg.start not in ('mask','prox','mask2') and set(start)!=set(mag):probes.append((tuple(sorted(mag)),targ-c[:,mag].sum(1),'magnitude'))
    seen=set();tr=[];masks=[];dr=[];errors=[];best=0
    for stage in range(cfg.rounds+1):
        if not probes:break
        inputs=[list(s) for s,_,_ in probes];vals=g.evaluate(inputs,rr);previous=min(errors,default=np.inf)
        for (s,pred,kind),y in zip(probes,vals):
            s=tuple(map(int,s));seen.add(s);masks.append(s);r=g.y-y;dr.append(r);errors.append(float(merit(r,cfg.risk)))
            tr.append(dict(stage=stage,kind=kind,selected=s,keep=y,predicted=pred,error=errors[-1],forecast_error=np.mean(abs(r-pred)),worlds=int((g.counts()-tick)[0])))
        order=np.argsort(errors,kind='stable');best=order[0];tr[-1]['winner']=int(best)
        if stage==cfg.rounds or (cfg.stop and errors[best]<=c3.floor(g.rec['dataset'])):break
        probes=[];reserved=set();parents=order[:2] if cfg.move=='beam' else [best]
        for par in parents:
            s=np.array(masks[par]);remaining=np.setdiff1d(np.arange(g.n),s);_,drop,add=p.exchanges(s,g.n);slope=c
            discrepancy=np.mean(abs(dr[par]-(targ-c[:,s].sum(1))))
            if cfg.refresh=='always' or (cfg.refresh=='conditional' and discrepancy>max(errors[par]/2,.0005)):
                slope=g.grad(g.points([s],rr))[:,g.cols]*g.dx[rr][:,g.cols]
            anchor=dr[par] if cfg.calibrate else targ-c[:,s].sum(1)
            est=anchor+(slope[:,drop]-slope[:,add]).T
            if cfg.move=='ridge' and len(dr)>1:
                X=np.array([np.isin(np.arange(g.n),m) for m in masks],float)-np.isin(np.arange(g.n),s)
                mismatch=np.array(dr)-(dr[par]-X@c.T)
                coef=X.T@np.linalg.solve(X@X.T+2*np.eye(len(X)),mismatch)
                est+=coef[add]-coef[drop]
            losses=merit(est,cfg.risk);ix=np.argsort(losses,kind='stable')
            options=[]
            for j in ix:
                key=tuple(sorted((set(s)-{drop[j]})|{add[j]}))
                if key not in seen|reserved:options.append((key,est[j],'single'))
                if len(options)>=8:break
            dual=cfg.move=='double' or (cfg.move=='adaptive' and stage and previous-errors[par]<c3.floor(g.rec['dataset'])) or (cfg.move=='trust' and tr[par]['forecast_error']<=max(errors[par],.001))
            if dual:
                options.extend(a for a in pair_proposals(slope,anchor,s,remaining) if a[0] not in seen|reserved)
                options.sort(key=lambda a:float(merit(a[1],cfg.risk)))
            if cfg.move=='uncertain' and len(options)>1:
                second=max(options[1:],key=lambda x:np.std(x[1]));options=[options[0],second,*options[1:]]
            for opt in options:
                if opt[0] in reserved:continue
                reserved.add(opt[0]);probes.append(opt)
                if len(probes)>=cfg.probes or len(parents)>1:break
            if len(probes)>=cfg.probes:break
    return np.array(masks[best]),tr,aux,cs[0]
