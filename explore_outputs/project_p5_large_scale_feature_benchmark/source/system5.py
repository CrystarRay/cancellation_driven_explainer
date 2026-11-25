"""Cold-process and repeated serving measurements, common initialization and verification."""
from run5 import *
import tempfile,subprocess
def worker(ds,m):
    start=time.perf_counter();recs=read('QUERY_COHORTS.json');r=next(x for x in recs if x['dataset']==ds and x['split']=='test');q=r['query'];seed=11 if ds=='wiki' else 0
    if ds=='wiki':p.native.queries=p.wiki_index
    rows=[]
    for rep in ['cold','repeat']:
        t=time.perf_counter();pool=pools()[ds,q]['1152'];g=load_game(r,seed,pool);t1=time.perf_counter()
        st=instrument(g);s0,_,_,_=wrap(g,8,m);t2=time.perf_counter();co=g.counts().copy();rr=withheld(g);yl=g.evaluate([s0],rr)[0];rem=g.evaluate([s0],rr,False)[0];t3=time.perf_counter()
        rows.append(dict(dataset=ds,method=m,query=q,run=rep,prepare_s=t1-t,select_s=t2-t1,verify_s=t3-t2,elapsed=t3-t,worlds=int(co[0]),back=int(co[2]),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,panel=abs(yl[:3]-g.y).mean()))
    save('tables/standalone_'+ds+'_'+m+'.json',rows)
def audit():
    init();import census5,enroll5
    # Use a fresh output tree while charging the exact frozen construction functions.
    times=[]
    with tempfile.TemporaryDirectory() as tmp:
        census5.OUT=Path(tmp);(Path(tmp)/'census').mkdir()
        for r in read('QUERY_COHORTS.json'):
            st=time.perf_counter();summary,manifest=census5.run_one(r);dt=time.perf_counter()-st
            assert manifest['pools']==pools()[r['dataset'],r['query']]
            times.append(dict(dataset=r['dataset'],query=r['query'],full_s=dt,census_s=summary['build_s'],candidate_s=dt-summary['build_s']))
    tab('construction.csv',times)
    held=[];enroll5.save=lambda f,x:held.extend(x)
    st=time.perf_counter();enroll5.reference_lock();sec=time.perf_counter()-st;assert held==read('REFERENCE_MANIFEST.json')
    cache=[json.loads((p.native.STORE/f'seed{sd}/prepare.json').read_text()) for sd in [11,29,47]]
    save('tables/shared_cost.json',dict(reference_bank_build_s=sec,caches=cache,reference_file_bytes=(OUT/'REFERENCE_MANIFEST.json').stat().st_size))
    rows=[]
    for ds in DS:
        r=next(x for x in read('QUERY_COHORTS.json') if x['dataset']==ds and x['split']=='test')
        for sd in ([11,29,47] if ds=='wiki' else [0]):
            g=load_game(r,sd,pools()[ds,r['query']]['1152']);s0,_,_,_=wrap(g,8,'P4')
            sv=np.asarray(s0);prev=g.counts().copy();st=time.perf_counter();errs=[c.nativecheck(g,g.points([sv],[0],k)[0]) for k in (True,False)]
            rows.append(dict(dataset=ds,query=r['query'],seed=sd,cold_max=max(errs),seconds=time.perf_counter()-st,**c.qualify(g)))
    tab('independent_native.csv',rows)
if __name__=='__main__':
    if len(sys.argv)>1:worker(*sys.argv[1:])
    else:
        entry=time.perf_counter();rows=[]
        for ds in DS:
            for m in ['P4','P2','matched']:
                st=time.perf_counter();subprocess.run([sys.executable,__file__,ds,m],check=True);r=read('tables/standalone_'+ds+'_'+m+'.json');dt=time.perf_counter()-st
                for v in r:v['process_wall_s_for_two']=dt
                rows+=r
        tab('standalone.csv',rows);audit()
