from pathlib import Path
import sys
OUT=Path(__file__).resolve().parents[1]
P6=OUT.parent/'project_p6_retained_state_search'
sys.path.insert(0,str(P6/'source'))
import common6 as orig
from common6 import p,c,s,b,old,run5,enroll5,census5,np,pd,torch,time,os,json,resource,hashlib,lru_cache,DS,K,init,ProcessPoolExecutor
from bench6 import acquire
from search6 import Policy,solve
from strict4 import canonical,exclusion_bank
def read(f):return json.loads((OUT/f).read_text())
def save(f,v):c.c3.write(OUT/f,v)
def rows(ph):return [r for r in read('locks/cohorts.json') if r['split']=='test'] if ph=='main' else read('locks/fresh.json')
@lru_cache(None)
def newp():return {(v['dataset'],v['query']):v for v in read('locks/fresh_pools.json')}
@lru_cache(None)
def newr():return {(v['dataset'],v['query']):v for v in read('locks/fresh_refs.json')}
def frame(r):
    return orig.pools()[r['dataset'],r['query']] if r['split']!='fresh' else newp()[r['dataset'],r['query']]['pools']
def game(r,sd,d,pool=None):
    if r['split']!='fresh':return orig.game(r,sd,d,pool)
    enroll5.refs=newr
    return enroll5.load_game(r,sd,pool or frame(r)[str(d)])
def jobs(ph):
    return [(r,sd,d,ph) for r in rows(ph) for sd in ([11,29,47] if r['dataset']=='wiki' and ph=='main' else [11] if r['dataset']=='wiki' else [0]) for d in ([576,1152] if ph=='main' else [1152])]
def state(n,msg,files):
    f='RESEARCH_STATE.json';z=read(f) if (OUT/f).exists() else {};z[n]=dict(message=msg,files=files,utc=time.strftime('%FT%TZ',time.gmtime()));save(f,z)
def fresh():
    init();past=orig.get('locks/cohorts.json')+p.queries()+c.c3.read('locks/cohorts.json')+c.read('COHORT_MANIFEST.json')+old.read('QUERY_COHORTS.json');out=[];mm=[];refs=[]
    for ds in DS:
        raw=p.raw(ds);df=p.wiki_index().reset_index() if ds=='wiki' else p.assets()[1].rename(columns={'e_idx':'query','u':'source','i':'destination','ts':'time'})
        hist=pd.read_csv(p.P/('tables/queries.csv' if ds=='wiki' else 'tables/reddit_queries.csv'))
        used={r['query'] for r in past if r['dataset']==ds}|set(hist['query']);pairs={(r['source'],r['destination']) for r in past if r['dataset']==ds}|set(zip(hist.source,hist.destination))
        bank=np.random.default_rng(610081).permutation(df['query'].iloc[:int(.62*len(df))])[:8192].reshape(2,-1)
        for j,win in enumerate(np.array_split(np.arange(int(.75*len(df)),len(df)),4)):
            for i in win[len(win)//2:]:
                v=df.iloc[i];q=int(v['query']);u,w=int(v.source),int(v.destination)
                if q in used or (u,w) in pairs:continue
                a=dict(dataset=ds,query=q,source=u,destination=w,time=float(v.time),batch=int(v.batch) if ds=='wiki' else -1,split='fresh',window=j)
                if ds=='wiki':
                    _,tree,_=p.native.query_structure(q);ev=np.r_[tree['edges1'].ravel(),tree['edges2'].ravel()]
                else:ev=[x[0] for x in census5.reddit(a)[0]]
                if len(set(ev)-{0})<12:continue
                rng=np.random.default_rng([61107,q]);a.update(fit_ids=rng.permutation(bank[0])[:160].tolist(),eval_ids=rng.permutation(bank[1])[:1024].tolist())
                out.append(a);used.add(q);pairs.add((u,w));break
            else:raise ValueError('No new eligible target')
        prev=old.read('QUERY_COHORTS.json')+orig.get('locks/cohorts.json')+out;held=old.read('REFERENCE_MANIFEST.json')+orig.get('locks/references.json')
        exclude={v for r in prev if r['dataset']==ds for v in r['fit_ids']}|{v for r in held if r['dataset']==ds for v in r['unseen']}
        block=np.vstack([exclusion_bank(ds),raw[list(exclude)],*[raw[r['fit_ids']].astype(float).mean(0)[None] for r in prev if r['dataset']==ds]])
        for r in [a for a in out if a['dataset']==ds]:
            census5.OUT=OUT;summary,m=census5.run_one(r);m['census']=summary;mm.append(m);cc=np.unique(np.array(m['pools']['72']['cols'])%172)
            used={canonical(raw[r['fit_ids']].astype(float).mean(0)[cc])};fit=[];test=[]
            for e in r['fit_ids']:
                h=canonical(raw[e,cc])
                if h not in used:fit.append(e);used.add(h)
                if len(fit)==24:break
            used.update(canonical(v) for v in block[:,cc])
            for e in r['eval_ids']:
                h=canonical(raw[e,cc])
                if h not in used:test.append(e);used.add(h)
                if len(test)==8:break
            assert len(test)==8 and len(fit)==24;refs.append(dict(dataset=ds,query=r['query'],fit=fit,unseen=test))
    save('locks/fresh.json',out);save('locks/fresh_pools.json',mm);save('locks/fresh_refs.json',refs)
if __name__=='__main__':
    from check6 import verify_code
    verify_code();init()
    for m in [*read('locks/models.json')['wikipedia'].values(),read('locks/models.json')['reddit']]:assert c.digest(m['path'])==m['sha256']
    fresh();save('locks/protocol.json',{str(f.relative_to(OUT)):c.digest(f) for f in [OUT/'BENCHMARK_PROTOCOL.md',*(OUT/'locks').glob('*.json')] if f.name!='protocol.json'})
    state('G0','Frozen sources and checkpoint hashes verified. Main and prospective cohorts locked.', ['locks/protocol.json'])
