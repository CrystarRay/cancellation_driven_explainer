from run5 import *
import subprocess
def jobs(ds,method):
    p.native.queries=p.wiki_index;qs=[r for r in read('QUERY_COHORTS.json') if r['dataset']==ds and r['split']=='test'][:4];sd=11 if ds=='wiki' else 0;rows=[]
    for stage in ['first','repeat']:
        start=time.perf_counter()
        for r in qs:
            q=r['query'];tick=time.perf_counter();g=load_game(r,sd,pools()[ds,q]['1152'])
            ss,_,_,_=wrap(g,8,method);co=g.counts().copy();rr=withheld(g);keep=g.evaluate([ss],rr);g.evaluate([ss],rr,False)
            rows.append(dict(dataset=ds,method=method,query=q,phase=stage,elapsed=time.perf_counter()-tick,panel=abs(keep[0,:3]-g.y).mean(),selection=co[0],verification=22,back=co[2],peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        elapsed=time.perf_counter()-start
        for v in rows[-4:]:v['four_query_workload_s']=elapsed
    tab(f'four_{ds}_{method}.csv',rows)
if __name__=='__main__':
    if len(sys.argv)>1:jobs(*sys.argv[1:])
    else:
        allrows=[]
        for ds in DS:
            for m in ['P4','P2','matched']:
                start=time.perf_counter();subprocess.run([sys.executable,__file__,ds,m],check=True)
                z=pd.read_csv(OUT/f'tables/four_{ds}_{m}.csv');z['full_process_s']=time.perf_counter()-start;allrows.append(z)
        tab('four_query.csv',pd.concat(allrows))
