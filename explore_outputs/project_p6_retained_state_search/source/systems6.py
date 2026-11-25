from bench6 import *
import subprocess,tempfile
def measure_enrollment():
    import common6
    original=ROOT;log=[];started=time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for name in ['locks','census','tables']:(root/name).mkdir()
        common6.ROOT=root;original_put=common6.put
        def timed(path,v):
            original_put(path,v);log.append(dict(f=str(path),since_start=time.perf_counter()-started))
        common6.put=timed
        common6.enroll()
        for f in ['cohorts','pools','references']:assert get(root/f'locks/{f}.json')==json.loads((original/f'locks/{f}.json').read_text())
    common6.ROOT=original;common6.put=original_put
    put('tables/enrollment_timing.json',log)
def worker(ds,m):
    sd=11 if ds=='wiki' else 0;p.native.queries=p.wiki_index
    rr=[r for r in get('locks/cohorts.json') if r['split']=='test' and r['dataset']==ds][:4];rows=[];used=set();pol=Policy(**get('locks/final.json')['policy'])
    for phase in ['first','repeat']:
        for r in rr:
            t=time.perf_counter();g=game(r,sd,1152);t1=time.perf_counter()
            sel=(solve(g,8,pol) if m=='P6' else acquire(g,8,m))[0];t2=time.perf_counter()
            cnt=g.counts();yl,yr,_=native_verify(g,[sel]);end=time.perf_counter()
            hits=0;total=0
            if ds=='wiki':
                blocks,_,_,_=p.native.cone(r['query'],tuple(g.events));_,_,_,h,peer,_,_,_=p.native.schedule()
                ids={int(j) for _,arr,*_ in blocks for key in [h,peer] for j in key[arr] if j}
                hits=len(ids&used);used|=ids;total=len(ids)
            rows.append(dict(dataset=ds,query=r['query'],method=m,phase=phase,context=t1-t,search=t2-t1,verify=end-t2,end=end-t,worlds=cnt[0],back=cnt[2],panel=abs(yl[0,:3]-g.y).mean(),cache_parent_ids=total,previous_parent_ids=hits,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    table('serving_'+ds+'_'+m+'.csv',rows)
def audit(job):
    r,sd=job;g=game(r,sd,1152);ss=solve(g,8,Policy(**get('locks/final.json')['policy']))[0];aa=g.points([ss],[0,1,2]);t=time.perf_counter();one=np.array([g.value(v[None])[0] for v in aa]);serial=time.perf_counter()-t;t=time.perf_counter();two=g.value(aa);batch=time.perf_counter()-t
    errs=[c.nativecheck(g,g.points([ss],[0],kind)[0]) for kind in [True,False]]
    assert max(*errs,abs(one-two).max())<(1e-8 if sd else 2e-5)
    return dict(dataset=r['dataset'],query=g.fn.query,seed=sd,serial=serial,batch=batch,parity=max(abs(one-two)),cold_keep=errs[0],cold_remove=errs[1])
def main():
    init();rr=get('locks/cohorts.json');jobs=[(next(r for r in rr if r['split']=='test' and r['dataset']==ds),sd) for ds in DS for sd in ([11,29,47] if ds=='wiki' else [0])]
    with ProcessPoolExecutor(4) as ex:table('fresh_native.csv',list(ex.map(audit,jobs)))
    for ds in DS:
        for m in ['P6','P2','ordinary']:
            start=time.perf_counter();subprocess.run([sys.executable,__file__,ds,m],check=True)
            path=ROOT/f'tables/serving_{ds}_{m}.csv';v=pd.read_csv(path);v['fresh_process_s']=time.perf_counter()-start;v.to_csv(path,index=False)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    elif sys.argv[1]=='setup':measure_enrollment()
    else:worker(*sys.argv[1:])
