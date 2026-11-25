"""Three-reference credit mixtures with all acquisitions charged."""
from run_b import *
NAMES=['gradient','midpoint','ig','ablation','author8']
def work(arg):
    job,mode=arg
    r,sd,d,phase=job;root=OUT/f'runs/main/{r["dataset"]}_{r["query"]}_{sd}_{d}'
    folder=root/'other_refs';folder.mkdir(exist_ok=True)
    if mode=='acquire':
        if (folder/'measurements.json').exists():return
        g=game(r,sd,d);scores={};measure=[]
        for m in NAMES:
            start=time.perf_counter();before=g.counts();details=[]
            if m=='gradient':
                gg=g.grad(g.x[None])[0,g.cols]
                for ri in range(3):scores[m+str(ri)]=gg*g.dx[ri,g.cols]
            else:
                for ri in (1,2):
                    if m=='author8':
                        v,cnt,sec,info=author(g,ri=ri);details.append(info)
                        if v is None:raise RuntimeError(('supplement cap',r['query'],ri))
                    else:v=b.credit(g,m,ri)
                    scores[m+str(ri)]=v
            measure.append(dict(method=m,counts=g.counts()-before,seconds=time.perf_counter()-start,info=details))
        np.savez_compressed(folder/'credits.npz',**scores);save(folder/'measurements.json',measure)
    else:
        run=Run(job,'mixture')
        if run.done:return
        v=np.load(folder/'credits.npz');meas={a['method']:a for a in read(folder/'measurements.json')}
        for m in NAMES:
            a=meas[m];cnt=np.array(a['counts']);sec=a['seconds'];stage='core' if m in ['ig','midpoint','gradient'] else 'medium' if m=='ablation' else 'owen'
            if m=='gradient':zz=v[m+'0']
            else:
                with np.load(root/stage/'scores.npz') as base:zz=base[m+'.4']
                metrics=pd.read_csv(root/stage/'metrics.csv');row=metrics[(metrics.method==m)&(metrics.k==4)].iloc[0];original_sec=row.acq_s
                if m=='ig' and (root/'clocks.csv').exists():
                    clocks=pd.read_csv(root/'clocks.csv');original_sec=clocks[(clocks.method==m)&(clocks.k==4)].clock_s.iloc[0]
                sec+=original_sec;cnt+=np.array([row.worlds,0,row.back,row.grad_rows],int)
            t=time.perf_counter();score=(zz+v[m+'1']+v[m+'2'])/3;sec+=time.perf_counter()-t
            run.rank('panel_'+m,score,cnt,sec,True)
        run.finish()
if __name__=='__main__':
    init()
    for sd in [11,29,47]:p.native.net_record(sd)
    with ProcessPoolExecutor(32) as ex:list(ex.map(work,[(job,sys.argv[1]) for job in jobs('main')]))
