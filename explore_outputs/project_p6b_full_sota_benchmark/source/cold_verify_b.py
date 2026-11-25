"""Replay newly selected historical masks against the underlying cold native reference."""
from common_b import *
def target(job):
    r,sd=job;ds=r['dataset'];q=r['query'];g=game(r,sd,1152);enroll5.withheld(g);out=[]
    for stage,m in [('core','P6'),('medium','wrap_ablation'),('owen','wrap_author8')]:
        folder=OUT/f'runs/main/{ds}_{q}_{sd}_1152/{stage}'
        while not (folder/'metrics.csv').exists():time.sleep(10)
        rows=pd.read_csv(folder/'metrics.csv');row=rows[(rows.method==m)&(rows.k==8)].iloc[0]
        ss=read(folder/'selections.json')[m+'.8'];stored=np.load(folder/'native.npz')
        for ri,icol in [(0,0),(25,3)]:
            for keep,name in [(True,'keep'),(False,'remove')]:
                x=g.points([ss],[ri],keep)[0];tm=time.perf_counter();res=c.nativecheck(g,x);cached=g.value(x[None])[0]
                raw=stored[name][int(row['index']),icol];gap=abs(raw-cached);assert max(res,gap)<(2e-8 if ds=='wiki' else 2e-5)
                out.append(dict(dataset=ds,seed=sd,query=q,method=m,k=8,d=1152,operation=name,reference=g.ids[ri],saved_logit=raw,cached_logit=cached,cold_residual=res,archive_residual=gap,seconds=time.perf_counter()-tm))
    return out
if __name__=='__main__':
    init()
    with ProcessPoolExecutor(4) as ex:rr=sum(ex.map(target,[(next(r for r in rows('main') if r['dataset']==ds),sd) for ds,sd in [('wiki',11),('wiki',29),('wiki',47),('reddit',0)]]),[])
    pd.DataFrame(rr).to_csv(OUT/'tables/cold_native.csv',index=False)
