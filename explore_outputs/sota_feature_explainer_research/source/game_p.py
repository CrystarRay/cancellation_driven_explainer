from p_core import *
from diagnose_p import references
import resource
from scipy.special import expit
class Game:
    def __init__(self,fn,cols,refs=None):
        self.fn,self.cols=fn,np.asarray(cols)
        self.x=fn.x.numpy().astype(float);self.refs=references(fn,cols) if refs is None else refs
        self.dx=self.x-self.refs;self.n=len(cols);self.y=float(fn.native);self.events=fn.events
        self.rows=self.calls=self.reverse=self.grows=0
    def value(self,values):
        with torch.no_grad():
            out=[]
            for x in torch.from_numpy(np.ascontiguousarray(values,dtype=float)).split(12):
                out.extend(self.fn(x).detach().cpu().numpy());self.rows+=len(x);self.calls+=1
        return np.array(out)
    def grad(self,values):
        out=[]
        for x in torch.from_numpy(np.ascontiguousarray(values,dtype=float)).split(4):
            v=x.requires_grad_(True);g=torch.autograd.grad(self.fn(v).sum(),v)[0]
            self.rows+=len(x);self.grows+=len(x);self.calls+=1;self.reverse+=1;out.extend(g.detach().numpy())
        return np.array(out)
    def points(self,sets,refs,keep=True):
        m=np.zeros((len(sets),self.n))
        for i,s in enumerate(sets):m[i,np.asarray(s,int)]=1.
        if not keep:m=1-m
        x=np.tile(self.x,(len(sets),len(refs),1));x[:,:,self.cols]=self.refs[refs][:,self.cols]+m[:,None,:]*self.dx[refs][:,self.cols]
        return x.reshape(-1,len(self.x))
    def evaluate(self,sets,refs,keep=True):
        return self.value(self.points(sets,refs,keep)).reshape(len(sets),len(refs))
    def counts(self):return np.array([self.rows,self.calls,self.reverse,self.grows])
def mask_baseline(game,k,seed,refs=(0,),steps=16):
    refs=list(refs);n=game.n;rng=np.random.default_rng(seed)
    logits=rng.normal(0,.1,n);logits+=np.log(k/(n-k))
    f0=game.value(game.refs[refs]);scale=max(np.max(abs(f0-game.y)),.002);a=b=0
    for t in range(steps):
        m=expit(logits);xs=game.refs[refs].copy();xs[:,game.cols]+=m*game.dx[refs][:,game.cols]
        y=game.value(xs);sl=game.grad(xs)[:,game.cols]*game.dx[refs][:,game.cols]
        worst=np.argmax(abs(y-game.y))
        # Lagrangian fidelity and soft cardinality; final discrete budget is exact.
        dm=np.sign(y[worst]-game.y)*sl[worst]/scale+2*(m.sum()-k)/k**2+.002*np.log((1-m)/m)/n
        dz=dm*m*(1-m);a=.9*a+.1*dz;b=.999*b+.001*dz*dz
        logits-=.2*(a/(1-.9**(t+1)))/(np.sqrt(b/(1-.999**(t+1)))+1e-8)
    m=expit(logits);s=np.argsort(-m,kind='stable')[:k]
    xs=game.refs[refs].copy();xs[:,game.cols]+=m*game.dx[refs][:,game.cols]
    return s,m,float(max(abs(game.value(xs)-game.y)))
def greedy(c,target,k):
    used=[];r=target.copy()
    for _ in range(k):
        losses=np.max(abs(r[:,None]-c),axis=0);losses[used]=np.inf
        j=int(np.argmin(losses));used.append(j);r-=c[:,j]
    return np.array(used)
def exact_greedy(game,refs,maxk):
    avail=list(range(game.n));s=[];sets=[]
    for _ in range(maxk):
        ys=game.evaluate([s+[i] for i in avail],refs);j=np.argmin(np.max(abs(ys-game.y),axis=1))
        s.append(avail.pop(j));sets.append(s.copy())
    return sets
