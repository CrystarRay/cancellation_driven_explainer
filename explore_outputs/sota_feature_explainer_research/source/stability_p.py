"""Supplementary development-only paired stability and standalone cost audit."""
from explainer_p import *
from selection_p import top
from p_core import F1
def jac(a,b):return len(set(a)&set(b))/len(set(a)|set(b))
def main():
    rows=[];fit=pd.read_csv(F1/'cohort.csv').query("split=='fit'")
    for q in registry().query("split=='dev'").index:
        for seed in [11,29,47]:
            fn,cols=context(q,seed);g=Game(fn,cols);t=time.perf_counter();grad=g.grad(g.x[None])[0]
            grad_s=time.perf_counter()-t;new=g.x.copy();new[cols]+=.001*(g.refs[0,cols]-g.x[cols])
            shift=g.value(new[None])[0]-g.y;g2=g.grad(new[None])[0]
            raw=fn.net.edge_raw_features[fit.event.to_numpy()].numpy()
            cond=g.x.copy()
            for d in range(2):
                cs=cols[cols//172==d]%172;other=np.setdiff1d(np.arange(172),cs)
                # Match using only unmasked coordinates from this event.
                candidate=np.argmin(((g.x[172*d+other]-raw[:,other])**2).sum(1))
                cond[172*d+cs]=raw[candidate,cs]
            ref=np.vstack([g.refs,cond]);cr=(g.x-ref)[:,cols]*grad[cols]
            for k in BUDGETS:
                ix=top(abs(cr[0]),k);ti=time.perf_counter();target=g.y-g.value(g.refs[:3]);best,_=adaptive(g,cr[:3],target,k,'anchored',int(q))
                sec=time.perf_counter()-ti+grad_s
                for i in [1,2,3,4,5]:
                    other=top(abs(cr[i]),k)
                    pp=cond.copy();pp[cols[best]]=g.x[cols[best]]
                    err=abs(g.y-g.value(pp[None])[0])
                    rows.append(dict(query=q,seed=seed,k=k,reference=i,jaccard=jac(ix,other),factual_shift=shift,
                        perturbed_jaccard=jac(ix,top(abs(g2[cols]*(new-g.refs[0])[cols]),k)),conditional_error=err,
                        changed=int(np.count_nonzero(ref[i,cols]-ref[0,cols])),grad_seconds=grad_s,anchored_seconds=sec))
    pd.DataFrame(rows).to_csv(ROOT/'tables/stability.csv',index=False)
if __name__=='__main__':main()
