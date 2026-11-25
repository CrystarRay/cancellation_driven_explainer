"""Restricted exact credit games and a prespecified second-reference sensitivity check."""
import sys,itertools,time,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
from independent_native import ROOT,OUT,EXP,numeric,deriv,load_context
sys.path.insert(0,str(EXP/'tgn_feature_explainer_fex4/source'))
import published
def corr(a,b):
    return spearmanr(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else np.nan
def rank(a):
    return np.lexsort((np.arange(len(a)),-abs(a)))
def effects(fn,x,r):
    z=np.tile(x,(len(x)+1,1));ix=np.arange(len(x));z[ix,ix]=r
    y=numeric(fn,z)
    return y[-1]-y[:-1]
def exact_credit(values,ngroups):
    m=int(np.log2(len(values)));assert ngroups in (1,2)
    n=m//ngroups
    def credit(perms):
        score=np.zeros(m);count=0
        for perm in perms:
            mask=0;count+=1
            for j in perm:
                new=mask|(1<<j);score[j]+=values[new]-values[mask];mask=new
        return score/count
    flat=credit(itertools.permutations(range(m)))
    if ngroups==1:return flat,flat.copy()
    a=list(itertools.permutations(range(n)));b=list(itertools.permutations(range(n,m)))
    owen=credit(x+y for left,right in [(a,b),(b,a)] for x in left for y in right)
    return flat,owen
class Table:
    def __init__(self,ref,x,cols,tab):
        self.r,self.x,self.c,self.table=ref,x,cols,tab
    def val(self,z):
        keep=z[:,self.c]==self.x[self.c]
        v=np.tile(self.r,(len(z),1));v[:,self.c]=np.where(keep,self.x[self.c],self.r[self.c]);assert np.array_equal(v,z)
        return self.table[keep@(1<<np.arange(len(self.c)))]
def restricted(seed,split,q,events):
    fn=load_context(seed,q,events);x=fn.x.detach().numpy().ravel();r=fn.ref.detach().numpy().ravel()
    n=6//len(events);parts=[];d=np.abs(x-r);t=time.perf_counter()
    for j in range(len(events)):
        order=j*172+rank(d[172*j:172*(j+1)])
        active=order[d[order]>1.e-12]
        assert len(active)>=n
        # Quantiles among actively changed coordinates, always include the largest.
        parts.append(active[np.linspace(0,max(0,len(active)-1),n).round().astype(int)])
    ids=np.concatenate(parts);m=len(ids);ref=x.copy();ref[ids]=r[ids]
    mask=((np.arange(1<<m)[:,None]>>np.arange(m))&1).astype(bool)
    xx=np.tile(ref,(1<<m,1));xx[:,ids]=np.where(mask,x[ids],ref[ids])
    vals=numeric(fn,xx)
    a,b=exact_credit(vals,len(events))
    singleton=vals[-1]-vals[((1<<m)-1)^(1<<np.arange(m))]
    adapter=published.Valuation(Table(ref,x,ids,vals),x,ref,events)
    author=published.run_temporal(adapter,q,1)
    np.random.seed(787919)
    kernel=published.shap.KernelExplainer(adapter.value,ref[None,:],link='identity').shap_values(x[None,:],silent=True,l1_reg=False,nsamples=2*len(x)+64)[0]
    excluded=np.setdiff1d(np.arange(len(x)),ids);assert np.all(author[excluded]==0) and np.all(kernel[excluded]==0)
    rows=[]
    for method,est,truth in [('kernelshap',kernel[ids],a),('temporal_owen',author[ids],b),('exact_flat',a,a),('exact_owen',b,b)]:
        err=abs(est-truth);gap=abs(sum(est)-(vals[-1]-vals[0]))
        if method in ('exact_flat','exact_owen','kernelshap') or len(events)==1:assert max(max(err),gap)<1e-8
        rows.append(dict(seed=seed,split=split,query=q,events='|'.join(map(str,events)),n_events=len(events),method=method,coordinates=m,coalitions=len(vals),intended_mae=np.mean(err),max_error=max(err),singleton_mae=np.mean(abs(est-singleton)),intended_spearman=corr(truth,est),reference_credit_sum_residual=gap,logit_span=vals.max()-vals.min(),seconds=time.perf_counter()-t))
    file=OUT/f"restricted_{split}_{seed}_{q}_{'_'.join(map(str,events))}.npz"
    np.savez_compressed(file,events=events,active_cells=ids,observed=x,reference=ref,coalition_logits=vals,exact_flat=a,exact_owen=b,flat=kernel[ids],temporal=author[ids],singleton=singleton)
    return rows
def run(split,seed):
    if split=='test':assert list((ROOT/'locks').glob('*release*')) or list((ROOT/'locks').glob('*confirm*'))
    tab=pd.read_csv(ROOT/'cohort.csv').query('split==@split').sort_values('batch')
    q=int(tab.iloc[0]['query']);tab=tab[tab['query']==q]
    out=[];secondary=[];rr=tab.set_index('category')
    for r in tab.itertuples():
        fn=load_context(seed,q,(r.event,));x=fn.x.detach().numpy().ravel();ref=fn.ref.detach().numpy().ravel()
        oracle=effects(fn,x,ref);zero=effects(fn,x,np.zeros_like(x))
        g=deriv(fn,x);a=np.abs(oracle);b=np.abs(zero)
        for name,baseline,actual in [('fitting_mean',ref,oracle),('zero',np.zeros_like(x),zero)]:
            est=g*(x-baseline);ab=np.abs(actual)
            secondary.append(dict(split=split,seed=seed,query=q,event=r.event,category=r.category,reference=name,local_mae=np.mean(abs(est-actual)),local_relative_mae=np.sum(abs(est-actual))/max(1e-12,ab.sum()),local_rank_spearman=corr(ab,abs(est)),reference_distance=np.linalg.norm(x-baseline),alternate_top16_overlap=len(set(rank(oracle)[:16])&set(rank(zero)[:16]))/16,both_reference_spearman=corr(a,b),mean_effect=ab.mean(),zero_reference_cells_with_observed_value=int(np.count_nonzero(x==0)),reference_norm=np.linalg.norm(baseline)))
        np.savez_compressed(OUT/f'alt_{split}_{seed}_{q}_{r.event}.npz',x=x,fitref=ref,grad=g,singleton_fit=oracle,singleton_zero=zero)
    for events in [[int(rr.loc['direct','event'])],[int(rr.loc['long','event'])],[int(rr.loc['direct','event']),int(rr.loc['long','event'])]]:
        if len(events)==2 and split=='test' and not (ROOT/'locks'/'two_event_qualified.json').exists():
            # The lead's release may combine one- and two-event qualification. The runner's explicit argument confirms it.
            if '--pair-confirmed' not in sys.argv:continue
        out.extend(restricted(seed,split,q,events))
    pd.DataFrame(out).to_csv(OUT/f'exact_{split}_{seed}.csv',index=False)
    pd.DataFrame(secondary).to_csv(OUT/f'altref_{split}_{seed}.csv',index=False)
if __name__=='__main__':torch.set_num_threads(1);run(sys.argv[1],int(sys.argv[2]))
