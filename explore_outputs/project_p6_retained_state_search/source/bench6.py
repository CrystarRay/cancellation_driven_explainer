from common6 import *
from search6 import *
from concurrent.futures import ProcessPoolExecutor
def acquire(g,k,m):
    if m in ['P2','P4','ordinary']:return run5.wrap(g,k,'matched' if m=='ordinary' else m)
    if m in ['gradient','ig','ablation']:
        scores=b.credit(g,m);return p.top(abs(scores),k),[],{},scores
    if m=='random':
        opts=run5.freshsets(g,k,6);y=g.evaluate(opts,[0,1,2]);return opts[np.argmin(abs(y-g.y).mean(1))],[],{},[]
    if m=='always_release':return s.solve(g,k,replace(s.BASE,refresh='always'))
    raise KeyError(m)
def one(job):
    r,sd,d,phase,policies,ks=job;ds=r['dataset'];q=r['query'];out=ROOT/f'runs/{phase}/{ds}_{q}_{sd}_{d}';out.mkdir(exist_ok=True,parents=True)
    if (out/'metrics.csv').exists():return
    start=time.perf_counter();g=game(r,sd,d);setup=time.perf_counter()-start
    traces={};attrs={};sel={};rows=[];goals=get('locks/settings.json') if (ROOT/'locks/settings.json').exists() else {}
    for k in ks:
        for name,pol in policies.items():
            tick=g.counts().copy();tm=time.perf_counter()
            z,tr,aux,credit=(solve(g,k,Policy(**pol)) if pol is not None else acquire(g,k,name))
            sec=time.perf_counter()-tm;cnt=g.counts()-tick;tag=name+'.'+str(k);key=canonical_set(z)
            assert len(set(key))==k and min(key)>=0 and max(key)<d
            sel[tag]=key;attrs[tag]=np.asarray(credit);traces[tag]=dict(steps=tr,info=aux)
            startrows=[v for v in tr if v.get('stage')==0]
            initial=min([abs(np.array(v.get('keep',v.get('retained')))-g.y).mean() for v in startrows],default=np.nan)
            rows.append(dict(dataset=ds,query=q,seed=sd,d=d,k=k,method=name,tag=tag,stage=phase,initial=initial,worlds=int(cnt[0]),batches=int(cnt[1]),back=int(cnt[2]),grad_rows=int(cnt[3]),selection_s=sec,setup_s=setup))
    opts=list(dict.fromkeys(sel.values()));idx={v:i for i,v in enumerate(opts)}
    keep,remove,vt=native_verify(g,opts)
    for v in rows:
        i=idx[sel[v['tag']]];v.update(index=i,verification_worlds=22,verify_s=vt/len(opts),warm_s=v['selection_s']+vt/len(opts),total_s=setup+v['selection_s']+vt/len(opts),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**c.stats(g.y,keep[i],remove[i]))
    put(out/'trace.json',traces);put(out/'selections.json',sel);np.savez_compressed(out/'credits.npz',**attrs)
    np.savez_compressed(out/'native.npz',events=g.events,cols=g.cols,x=g.x,refs=g.refs,ids=g.ids,y=g.y,keep=keep,remove=remove)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
def catalog(phase):
    if phase=='dev':return {**{n:asdict(v) for n,v in TRIALS.items()},**dict.fromkeys(['P2','P4','ordinary'])}
    return get('locks/'+phase+'.json')['methods']
def runphase(phase):
    init();cat=catalog(phase);poolphase={'combine':'select','refine':'select','prune2':'prune','ablate':'prune'}.get(phase,phase)
    if phase.startswith('prune'):poolphase='prune'
    if phase=='test':
        assert all(c.digest(ROOT/'source'/n)==h for n,h in get('locks/freeze.json')['sources'].items())
    assert 'G1' in get('RESEARCH_STATE.json')
    jobs=[(r,sd,d,phase,cat,K if phase=='test' else [8,32]) for r in get('locks/cohorts.json') if r['split']==poolphase for sd in ([11,29,47] if phase=='test' and r['dataset']=='wiki' else [11] if r['dataset']=='wiki' else [0]) for d in ([288,576,1152] if phase=='dev' else [576,1152])]
    for sd in set(j[1] for j in jobs if j[0]['dataset']=='wiki'):p.native.net_record(sd)
    with ProcessPoolExecutor(int(os.getenv('P6_WORKERS',24))) as ex:list(ex.map(one,jobs))
    z=data(phase);table(phase+'.csv',z)
def data(phase):
    return pd.concat([pd.read_csv(f) for f in sorted((ROOT/f'runs/{phase}').glob('*/metrics.csv'))],ignore_index=True)
if __name__=='__main__':runphase(sys.argv[1])
