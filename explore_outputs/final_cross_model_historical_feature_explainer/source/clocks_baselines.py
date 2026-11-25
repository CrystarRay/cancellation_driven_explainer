"""Isolated process clocks including load, acquisition, verification and peak RSS."""
import sys,time,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
if len(sys.argv)>1:
    from benchmark import *
    ds,arch,seed,m=sys.argv[1:];seed=int(seed);h=Host(ds,arch,seed);dim=h.raw.shape[1]
    q=[r for r in read(ROOT/f'configs/{ds}_cohort.json') if r['split']=='test'][:4]
    d=24 if ds=='uci' else 72;ks=[4];times=[];counts=[];errors=[]
    for r in q:
        t=time.perf_counter();g=game(h,r,d)
        if m=='P6':ss=solve(g,4,POL)[0]
        elif m in ['P4','P2','mask']:ss=rel.run5.wrap(g,4,m)[0]
        elif m in ('forward','backward'):
            import run_b
            from unittest.mock import patch
            with patch.object(run_b,'K',ks):out,_=greedy(g,m=='backward',32768)
            ss=out[4][0]
        else:
            name=m.split('_')[0]
            if name=='owen':cr=owen(g,dim,32768)
            elif name=='random':cr=np.random.default_rng([79001,g.fn.query,d]).random(d)
            else:cr=rel.b.credit(g,name)
            ss=rel.s.solve(g,4,rel.s.BASE,initial=cr)[0] if m.endswith('_search') else rel.p.top(abs(cr),4)
        before=g.counts();held=np.tile(g.x,(8,1));held[:,g.cols]=h.raw[np.ix_(r['withheld'],g.cols%dim)]
        g.refs=np.vstack([g.refs,held]);g.dx=g.x-g.refs;rr=[0,1,2,*range(25,33)]
        keep=g.evaluate([ss],rr)[0];g.evaluate([ss],rr,False)
        times.append(time.perf_counter()-t);counts.append(before);errors.append(float(abs(keep[:3]-g.y).mean()))
        if len(times)==1:print('FIRST',flush=True)
    print(json.dumps(dict(dataset=ds,model=arch,seed=seed,method=m,d=d,k=4,queries=[r['query'] for r in q],times=times,worlds=[int(v[0]) for v in counts],backward=[int(v[2]) for v in counts],host_prepare=h.prep,panel=errors,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
else:
    from concurrent.futures import ThreadPoolExecutor
    def clock(tup):
        ds,m,s,method=tup;f=root/f'tables/clocks/{ds}_{m}_{method}.json';f.parent.mkdir(exist_ok=True)
        if f.is_file():return
        t=time.perf_counter();p=subprocess.Popen([str(root/'run.sh'),'source/clocks_baselines.py',ds,m,s,method],stdout=subprocess.PIPE,text=True);first=None
        for line in p.stdout:
            if line.strip()=='FIRST':first=time.perf_counter()-t
            if line.startswith('{'):data=json.loads(line)
        assert p.wait()==0 and first is not None
        data.update(cold_process_s=first,amortized_four_s=(time.perf_counter()-t)/4);f.write_text(json.dumps(data,indent=2)+'\n')
    tasks=[(ds,m,'11' if (ds,m)==('wiki','TGN') else '7821' if ds=='uci' else '0',method) for ds in ('wiki','reddit','uci') for m in ('TGN','TGAT') for method in ('P6','P2','P4','gradient','midpoint','ig','ablation','owen','gradient_search','ig_search','ablation_search','owen_search','mask','random','forward','backward')]
    with ThreadPoolExecutor(18) as pool:list(pool.map(clock,tasks))
