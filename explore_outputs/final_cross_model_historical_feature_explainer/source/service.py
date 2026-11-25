"""Fresh host setup, sequential first-four-query service and gradient completeness checks."""
from interface import *
from hosts import torch
import sys
def run(ds,arch,seed):
    t=time.perf_counter();svc=HistoricalFeatureExplainer(ds,arch,seed);host_s=time.perf_counter()-t;records=[r for r in svc.cohort.values() if r['split']=='test'][:4]
    seq=[];rw=96 if ds=='uci' else 1152
    for i,r in enumerate(records):
        item=svc.explain(r['query'],rw,8);row={n:item[n] for n in ('query','context_s','selection_s','total_online_s','selection_worlds','verification_worlds','process_peak_kib')}
        seq.append(row)
        if i==0:dump(ROOT/f'tables/example_{ds}_{arch}_{seed}.json',item)
    dev=next(iter(svc.cohort.values()));g=game(svc.host,dev,rw);delta=g.y-g.value(g.refs[:1])[0];ig=[]
    for n in (4,8,16,32):
        a,w=np.polynomial.legendre.leggauss(n);vec=(w@g.grad(g.refs[0]+(a[:,None]+1)*g.dx[0]/2))*g.dx[0]/2
        ig.append(dict(steps=n,sum=vec.sum(),residual=abs(delta-vec.sum())))
    dump(ROOT/f'tables/service_{ds}_{arch}_{seed}.json',dict(cold_to_first=host_s+seq[0]['total_online_s'],per_query_amortized=(host_s+sum(a['total_online_s'] for a in seq))/len(seq),initialization_s=host_s,measurements=seq,ig=ig,delta=delta))
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
