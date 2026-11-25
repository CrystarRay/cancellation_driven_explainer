"""Native retained/removed residual search on original historical coordinates."""
from common3 import *
from dataclasses import dataclass,replace,asdict
@dataclass(frozen=True)
class Policy:
    rule:str='hard'
    risk:str='mean'
    panel:str='common'
    bank:bool=False
    feedback:bool=True
    rounds:int=2
    move:str='single'
    stop:bool=False
    panel_size:int=3
    fresh:str='never'
    init:str='greedy'
    cancel:float=0.
    second:bool=True

BASE=Policy()
VAR={
 'A_keep':replace(BASE,rule='keep'),'A_hard':BASE,'A_soft':replace(BASE,rule='soft'),
 'A_retention_first':replace(BASE,rule='retention'),'A_pareto':replace(BASE,rule='pareto'),
 'C_population':replace(BASE,bank=True),'C_max':replace(BASE,risk='max',bank=True),
 'C_cvar':replace(BASE,risk='tail',bank=True),'C_conditional':replace(BASE,panel='conditional',bank=True),
 'C_diverse':replace(BASE,panel='diverse',bank=True),'C_random':replace(BASE,panel='random',bank=True),
 'D_pair':replace(BASE,move='pair'),'D_beam':replace(BASE,move='beam'),
 'D_ridge':replace(BASE,move='ridge'),'D_conditional':replace(BASE,fresh='conditional',rounds=1),
 'D_refresh':replace(BASE,fresh='always',rounds=1),
 'F_stop':replace(BASE,stop=True),'F_disagreement':replace(BASE,move='uncertain'),
 'E_hybrid':replace(BASE,init='mask',rounds=1),'E_mask':replace(BASE,init='mask',rounds=0),
 'E_seed2':replace(BASE,init='mask2',rounds=0)}
def risk(z,mode):
    a=np.abs(z)
    if mode=='max':return a.max(axis=-1)
    if mode=='tail':
        # Empirical CVaR at 50%, including the fractional boundary observation.
        a=np.sort(a,axis=-1)[...,::-1];n=a.shape[-1]/2;m=int(n)
        return (a[...,:m].sum(axis=-1)+(n-m)*a[...,min(m,a.shape[-1]-1)])/n
    return a.mean(axis=-1)
def order(er,supp,rule,tau):
    gap=np.maximum(0.,tau-supp)
    if rule=='keep':return np.argsort(er,kind='stable')
    if rule=='soft':return np.argsort(er+gap,kind='stable')
    if rule=='retention':return np.lexsort((er,-supp,er>er.min()+tau))
    if rule=='pareto':
        # Closest to the two separate ideal values in logit units (Chebyshev).
        return np.lexsort((er,np.maximum(er-er.min(),supp.max()-supp)))
    return np.lexsort((er,gap))
def soft_mask(g,k,rr,seed):
    m=old.project(np.random.default_rng(seed).normal(k/g.n,.02,g.n),k);history=[]
    s=1 if g.y>=0 else -1;tau=floor(g.rec['dataset'])
    for step in range(2):
        x=np.tile(g.refs[rr],(2,1));d=g.dx[rr][:,g.cols];x[:,g.cols]+=np.vstack([m*d,(1-m)*d])
        y=g.value(x);gr=g.grad(x)[:,g.cols];n=len(rr)
        err=y[:n]-g.y;sup=s*(g.y-y[n:]);j=int(np.argmin(sup))
        derivative=(np.sign(err)[:,None]*gr[:n]*d).mean(0)
        if sup[j]<tau:derivative-=s*gr[n+j]*d[j]
        history.append(dict(keep=abs(err).mean(),minsup=sup.min(),fractional=float(np.mean(m*(1-m)))))
        m=old.project(m-.45*derivative/(np.linalg.norm(derivative)+1e-14),k)
    x=g.refs[rr].copy();x[:,g.cols]+=m*g.dx[rr][:,g.cols]
    return np.argsort(-m,kind='stable')[:k],dict(soft=m,objective_trace=history,continuous_error=np.mean(abs(g.value(x)-g.y)))
def search(g,k,cfg):
    if len(g.refs)!=25:raise ValueError('Selection requires the fitting reference bank only')
    start=g.counts();sgn=1 if g.y>=0 else -1;tau=floor(g.rec['dataset'])
    credit=g.grad(g.x[None])[0][g.cols]*g.dx[:,g.cols];rng=np.random.default_rng([3091,g.fn.query,k])
    rr=(list(rng.choice(np.arange(1,25),2,False)) if cfg.panel=='random' else [])
    rr=([0]+rr if rr else old.choose_panel(g,credit,cfg.panel))[:cfg.panel_size]
    target=g.y-g.value(g.refs[rr]);c=credit[rr];info=dict(panel=rr)
    def bits(ids):
        m=np.zeros(g.n,dtype=bool);m[ids]=True;return m
    mag=np.argsort(-abs(c[0]),kind='stable')[:k]
    first=p.greedy(c,target,k) if cfg.init=='greedy' else mag
    if cfg.init=='signed':first=np.argsort(-sgn*np.mean(c,axis=0),kind='stable')[:k]
    if cfg.init.startswith('mask'):first,info['mask']=soft_mask(g,k,[0,1],int(cfg.init=='mask2'))
    candidates=[(bits(first),'initializer')]
    if cfg.second and cfg.init!='mask' and cfg.init!='mask2' and set(first)!=set(mag):candidates.append((bits(mag),'magnitude'))
    trace=[];seen=set();masks=[];keeps=[];removes=[];winner=0
    for stage in range(cfg.rounds+1):
        if not candidates:break
        ix=[np.flatnonzero(m) for m,_ in candidates];yl=g.evaluate(ix,rr);yr=g.evaluate(ix,rr,False)
        for (m,kind),y1,y2 in zip(candidates,yl,yr):
            masks.append(m);keeps.append(g.y-y1);removes.append(g.y-y2);seen.add(m.tobytes())
            trace.append(dict(stage=stage,proposal=kind,mask=np.flatnonzero(m),keep_logits=y1,remove_logits=y2,worlds=int((g.counts()-start)[0])))
        masks_arr=np.array(masks);loss=risk(np.array(keeps),cfg.risk);sp=sgn*np.array(removes)
        ordering=order(loss,sp.min(1),cfg.rule,tau);winner=ordering[0]
        trace[-1]['incumbent']=int(winner)
        if stage==cfg.rounds:break
        b=masks[winner];spread=risk((~b)@credit.T,'tail')
        if cfg.stop and loss[winner]<tau and min(sp[winner])>=tau and spread<=3*tau:break
        proposals=[];parents=list(ordering[:2]) if cfg.move=='beam' else [winner]
        for parent in parents:
            b=masks[parent];idx=np.flatnonzero(b);delta=keeps[parent]
            slope=c
            if cfg.fresh=='always' or (cfg.fresh=='conditional' and np.max(abs(delta-(target-c@b)))>.5*max(np.max(abs(delta)),tau)):
                slope=g.grad(g.points([idx],rr))[:,g.cols]*g.dx[rr][:,g.cols]
            drop,add=np.meshgrid(idx,np.flatnonzero(~b),indexing='ij');drop=drop.ravel();add=add.ravel()
            ch=(slope[:,add]-slope[:,drop]).T
            anchor=delta if cfg.feedback else target-c@b
            err=anchor-ch
            if cfg.move=='ridge' and len(masks)>1:
                X=masks_arr.astype(float)-b
                residual=np.array(keeps)-(delta-X@c.T)
                coef=X.T@np.linalg.solve(X@X.T+np.eye(len(X))*2,residual)
                err+=coef[add]-coef[drop]
            prob=risk(err,cfg.risk)
            if cfg.bank:
                # Transport the average measured offset to other empirical fitting donors.
                bankerr=(~b)@credit.T+(credit[:,drop]-credit[:,add]).T
                bankerr+=np.mean(anchor-(~b)@c.T)
                prob=risk(bankerr,cfg.risk)
            sup=(sgn*(removes[parent]+(c[:,add]-c[:,drop]).T)).min(1)
            if cfg.cancel:
                mass=abs(c[0,~b]).sum()+abs(c[0,drop])-abs(c[0,add]);prob+=cfg.cancel*(mass-abs(c[0,~b].sum()+c[0,drop]-c[0,add]))
            rank=order(prob,sup,cfg.rule,tau)
            unique=[]
            for j in rank:
                m=b.copy();m[drop[j]]=False;m[add[j]]=True
                if m.tobytes() not in seen:unique.append((m,'single',j))
                if len(unique)>=8:break
            if not unique:continue
            proposals.append(unique[0][:2])
            if cfg.move=='pair':
                j=unique[0][2];z=next(h for h in rank if drop[h]!=drop[j] and add[h]!=add[j])
                m=unique[0][0].copy();m[drop[z]]=False;m[add[z]]=True;proposals.append((m,'double'))
            elif cfg.move=='uncertain':
                z=max(unique,key=lambda a:np.std(err[a[2]]));proposals.append((z[0],'disagreement'))
            elif cfg.move!='beam' and len(unique)>1:proposals.append(unique[1][:2])
        if cfg.move=='beam' and len(proposals)==1 and len(unique)>1:proposals.append(unique[1][:2])
        candidates=[];local=set()
        for m,kind in proposals:
            token=m.tobytes()
            if token not in seen|local:candidates.append((m,kind));local.add(token)
            if len(candidates)==(2 if cfg.second else 1):break
    return np.flatnonzero(masks[winner]),trace,info,credit[0]
