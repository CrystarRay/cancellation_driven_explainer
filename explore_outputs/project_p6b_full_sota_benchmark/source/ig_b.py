"""Fixed higher-order quadrature sensitivity; the release IG16 remains the registered comparator."""
from run_b import *
def task(job):
    run=Run(job,'ig64')
    if run.done:return
    g=run.g;st=time.perf_counter();before=g.counts()
    nodes,w=np.polynomial.legendre.leggauss(64);v=(w@g.grad(g.refs[0]+((nodes+1)/2)[:,None]*g.dx[0]))/2*g.dx[0]
    cnt=g.counts()-before;t=time.perf_counter()-st
    run.rank('ig64',v[g.cols],cnt,t,True)
    # Diagnostic endpoint only after all selections have been committed.
    delta=g.y-g.value(g.refs[:1])[0]
    archive=P6/f'runs/test/{run.ds}_{run.q}_{run.sd}_{run.d}/credits.npz'
    with np.load(archive) as ar:old=ar['ig.4']
    save(run.folder/'integration.json',dict(factual=g.y,delta=delta,residual16=abs(old.sum()-delta),residual64=abs(v.sum()-delta),l1_change=abs(v[g.cols]-old).sum(),extra_diagnostic_worlds=1))
    run.finish()
if __name__=='__main__':
    init()
    for sd in [11,29,47]:p.native.net_record(sd)
    with ProcessPoolExecutor(16) as ex:list(ex.map(task,jobs('main')))
