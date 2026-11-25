"""Native, event-addressed historical explanation methods. All external imports are frozen assets."""
from s4_common import *
import resource
from measure import Oracle,attributes
import published,agop
RANK=8
BUDGETS=(4,8,16,32)
GEOMS=('agop','meanaware','centered','pca','none')
@lru_cache(3)
def geometry(seed):
    z=np.load(F1/f'seed{seed}/geometry.npz')
    g=z['fit_gradients'];mu=g.mean(0)
    mats={'agop':g.T@g/len(g),'centered':np.cov(g.T,bias=True),'pca':z['PCA']}
    bases={k:np.linalg.eigh(m)[1][:,::-1][:,:RANK].copy() for k,m in mats.items()}
    bases['meanaware']=np.linalg.qr(np.column_stack([mu,bases['centered'][:,:RANK-1]]))[0]
    energies={k:(u*np.sqrt(np.maximum(0,np.diag(u.T@mats['agop']@u)))) for k,u in bases.items()}
    # The PCA control uses its own variance weights, normalized trace affects no group ranking.
    for k in ['centered','pca']:
        u=bases[k];energies[k]=u*np.sqrt(np.maximum(0,np.diag(u.T@mats[k]@u)))
    for u in bases.values():assert np.max(abs(u.T@u-np.eye(RANK)))<1e-10
    return bases,energies,mu
def panel(query,n=32):
    t=pd.read_csv(ROOT/'tables/donors.csv');t=t[t['query']==query]
    ev=tuple(t.event.astype(int));cols=np.concatenate([np.array(json.loads(s)[:n])+172*i for i,s in enumerate(t.coordinates)])
    return ev,cols
def projected(op,g,kind):
    if kind=='none':return g*(op.x-op.r)
    u=geometry(op.fn.seed)[0][kind]
    return ((g.reshape(-1,172)@u)@u.T).ravel()*(op.x-op.r)
def moments(op,kind):
    u=geometry(op.fn.seed)[1][kind]
    return (op.x-op.r).reshape(-1,172)[:,:,None]*u
class CutRows(native.HistoricalRows):
    def choose(self):
        # Prefer an endpoint, then the closest attention-layer sink. Intercept all readout uses of its state.
        for level in (2,1,0):
            nz=self.memix[level][self.memix[level]!=0]
            if len(nz):
                self.cut=int(nz[0]);break
        else:self.cut=0;return
        blocks=native.cone(self.query,self.events)[0];ids=np.concatenate([v[1] for v in blocks])
        row=ids[self.cut-1];groups,recs,start,*_=native.schedule()
        batch=np.searchsorted(start,row,side='right')-1
        node,_,e,_=[v[row-start[batch]] for v in recs[batch]]
        src=groups[batch][0][groups[batch][3]==e][0]
        self.role='source' if node==src else 'destination'
    def _read(self,update,x,change):
        if getattr(self,'take_cut',False) and self.cut:
            self.hidden=update(torch.tensor([self.cut]))[:,0]
            self.probe=x.new_zeros((1,172),requires_grad=True)
            def perturbed(ix):
                return update(ix)+(ix==self.cut)[...,None]*self.probe
            return super()._read(perturbed,x,change)
        return super()._read(update,x,change)
def backtrack(fn):
    fn.choose();fn.take_cut=True
    x=fn.x.detach().clone().requires_grad_(True)
    try:
        y=fn(x[None]).sum()
        if not fn.cut:
            g=torch.autograd.grad(y,x)[0].numpy()
            return {k:g.copy() for k in ('agop','meanaware','centered','pca','hidden','cut_only','full','local')},dict(cut=0,bypass_fraction=1.,projection_loss=0.,identity_error=0.)
        g,r=torch.autograd.grad(y,(x,fn.probe),retain_graph=True)
        def pull(a):return torch.autograd.grad(fn.hidden,x,grad_outputs=a,retain_graph=True)[0]
        routed=pull(r);bypass=g-routed
        geom=S3/f'geometry/seed{fn.seed}';final={}
        # Average the equally weighted R0 input-subspace images over independent fitting contexts.
        with np.load(geom/f'{fn.role}_fit_images.npz') as bank:
            for name,key in [('agop','agop'),('meanaware','covmean'),('centered','gradcov'),('pca','pca')]:
                z=bank[key][:,:RANK].reshape(-1,172);u=torch.tensor(np.linalg.eigh(z.T@z)[1][:,-RANK:].copy())
                proj=pull(r@u@u.T);final[name]=(bypass+proj).numpy()
                if name=='agop':final['cut_only']=proj.numpy()
        with np.load(geom/f'{fn.role}_hidden.npz') as z:u=torch.tensor(z['hidden_agop'])
        final['hidden']=(bypass+pull(r@u@u.T)).numpy()
        local=r/(r.norm()+1e-300)
        final['local']=(bypass+pull((r*local).sum()*local)).numpy()
        final['full']=g.numpy()
        return final,dict(cut=fn.cut,role=fn.role,bypass_fraction=float(bypass.norm()/(g.norm()+1e-300)),projection_loss=float(np.linalg.norm(final['agop']-final['full'])/(g.norm()+1e-300)),identity_error=float(np.max(abs(final['local']-final['full']))))
    finally:fn.take_cut=False
def order(v):return np.argsort(-np.asarray(v),kind='stable')
def masks(op,sets,retain=False):
    a=np.tile(op.r if retain else op.x,(len(sets),1))
    for i,s in enumerate(sets):
        ix=np.asarray(s,dtype=int);a[i,ix]=(op.x if retain else op.r)[ix]
    return a
def group_greedy(op,k,kind,columns):
    if kind=='none':raise ValueError('Use signed-gradient selection for the no-geometry comparator')
    embedding=moments(op,kind).reshape(-1,RANK)
    state=np.zeros((2,RANK));used=[];pool=np.array(columns)
    for _ in range(k):
        e=embedding[pool];gains=2*(e*state[pool//172]).sum(1)+(e*e).sum(1)
        i=int(np.argmax(gains));c=pool[i];state[c//172]+=embedding[c];used.append(int(c));pool=np.delete(pool,i)
    return used
def search(op,credit,k,mode,seed,budget=6,priority=None):
    """Start with magnitude and both signed objectives. Spend remaining trials on incumbent exchanges."""
    cols=op.columns;v=credit[cols];priority=np.abs(v) if priority is None else priority[cols]
    rng=np.random.default_rng([10039,int(seed),int(op.fn.query),k])
    seen=set();trace=[];winner=None;best=-1.
    def offer(s):
        key=tuple(sorted(map(int,s)))
        if key in seen:return False
        seen.add(key);return True
    def run(proposals):
        nonlocal best,winner
        vals=op.val(masks(op,proposals))
        for s,y in zip(proposals,vals):
            effect=float(op.fn.native-y)
            trace.append(dict(group=list(map(int,s)),effect=effect))
            if abs(effect)>best:best=abs(effect);winner=list(s)
    for stage in range(2):
        batch=[]
        for j in range(min(3,budget-3*stage)):
            if mode=='random':s=rng.choice(cols,k,replace=False)
            elif stage==0:s=cols[order([priority,v,-v][j])[:k]]
            else:
                base=list(winner if mode=='iter' else cols[order(priority)[:k]])
                sign=np.sign(next(t['effect'] for t in trace if sorted(t['group'])==sorted(base))) if mode=='iter' else 1
                sign=sign or 1
                b=np.array(base);other=cols[~np.isin(cols,b)]
                n=min(1+j,k,len(other));scores=credit*sign
                drop=b[order(-scores[b])[:n]]
                add=other[order(scores[other])[j:j+n]]
                s=list(b[~np.isin(b,drop)])+list(add)
            for attempt in range(300):
                if len(s)==k and offer(s):break
                # Tied/all-zero scores still get equally budgeted, unique proposals.
                base=np.array(s if len(s)==k else cols[:k]);s=base.copy()
                s[rng.integers(k)]=rng.choice(cols[~np.isin(cols,base)])
            else:raise RuntimeError('Unique proposal space exhausted')
            batch.append(s)
        if batch:run(batch)
    return np.asarray(winner,dtype=int),trace
