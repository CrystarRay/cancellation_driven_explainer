"""Discrete proposals for worst-reference logit retention."""
from game_p import *
def top(values,k):return np.argsort(-values,kind='stable')[:k]
def exchanges(s,n):
    s=np.array(sorted(s));other=np.setdiff1d(np.arange(n),s)
    return s,np.repeat(s,len(other)),np.tile(other,len(s))
def best_swap(s,c,residual):
    s,drop,add=exchanges(s,c.shape[1])
    loss=np.max(np.abs(residual[:,None]+c[:,drop]-c[:,add]),axis=0)
    idx=int(np.argmin(loss));new=np.array(sorted((set(s)-{drop[idx]})|{add[idx]}))
    return new,float(loss[idx])
def descend(s,c,target):
    for _ in range(12):
        r=target-c[:,s].sum(1);new,loss=best_swap(s,c,r)
        if loss>=max(abs(r))-1e-12:break
        s=new
    return np.sort(s)
def surrogate_bank(c,target,k,seed):
    n=c.shape[1];rng=np.random.default_rng(seed)
    starts=[top(abs(c[0]),k),top(np.max(abs(c),axis=0),k),greedy(c,target,k)]
    starts.extend(rng.choice(n,k,replace=False) for _ in range(9))
    proposals=[np.sort(starts[0])];seen={tuple(proposals[0])}
    for v in [descend(start,c,target) for start in starts]+starts:
        key=tuple(sorted(v))
        if key not in seen:proposals.append(np.array(key));seen.add(key)
    while len(proposals)<6:
        key=tuple(sorted(rng.choice(n,k,replace=False)))
        if key not in seen:proposals.append(np.array(key));seen.add(key)
    return proposals[:6]
def run_search(game,c,target,k,mode,seed):
    rr=[0,1,2];rng=np.random.default_rng(seed)
    if mode=='random':bank=[rng.choice(game.n,k,replace=False) for _ in range(6)]
    elif mode=='greedy6':
        starts=[top(abs(c[0]),k),top(abs(c).mean(0),k),greedy(c,target,k)]+[greedy(c[j:j+1],target[j:j+1],k) for j in range(3)]
        bank=[];seen=set()
        for v in starts:
            key=tuple(sorted(v))
            while key in seen:
                a=np.array(key);a[rng.integers(k)]=rng.choice(np.setdiff1d(np.arange(game.n),a));key=tuple(sorted(a))
            seen.add(key);bank.append(np.array(key))
    elif mode=='static':bank=surrogate_bank(c,target,k,seed)
    else:raise ValueError(mode)
    ys=game.evaluate(bank,rr);loss=np.max(abs(game.y-ys),axis=1);i=np.argmin(loss)
    return bank[i],[(list(map(int,s)),list(map(float,y))) for s,y in zip(bank,ys)]
