from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
P5=ROOT.parent/'project_p5_large_scale_feature_benchmark'
sys.path.insert(0,str(P5/'source'))
import base5 as old, census5, enroll5, run5, competitors5
from base5 import p,c,s,b,np,pd,torch,DS,K,WIDTH,cfg,init,ProcessPoolExecutor,os,time,resource,lru_cache,hashlib,json
from strict4 import exclusion_bank, canonical
def get(f):return json.loads((ROOT/f).read_text())
def put(f,v):c.c3.write(ROOT/f,v)
def table(f,rows):pd.DataFrame(rows).to_csv(ROOT/'tables'/f,index=False)
def node(n,action,result,files):
    path='RESEARCH_STATE.json';states=get(path) if (ROOT/path).exists() else {}
    states[n]=dict(action=action,result=result,evidence=files,utc=time.strftime('%FT%TZ',time.gmtime()))
    put(path,states);(ROOT/'RESEARCH_TREE.md').write_text('# Executed P6 research tree\n\n'+'\n\n'.join(f'**{k} · {v["action"]}** {v["result"]}' for k,v in states.items())+'\n')
@lru_cache(None)
def pools():return {(r['dataset'],r['query']):r['pools'] for r in get('locks/pools.json')}
@lru_cache(None)
def refs():return {(r['dataset'],r['query']):r for r in get('locks/references.json')}
def game(r,seed,d,pool=None):
    enroll5.refs=refs
    return enroll5.load_game(r,seed,pool or pools()[r['dataset'],r['query']][str(d)])
def native_verify(g,sets):
    if len(g.refs)!=25:raise ValueError('Verification must start from fitting-only game')
    ids=enroll5.withheld(g);start=time.perf_counter()
    keep=g.evaluate(sets,ids);remove=g.evaluate(sets,ids,False)
    return keep,remove,time.perf_counter()-start
def enroll():
    init();past=old.read('QUERY_COHORTS.json');prior=p.queries()+c.c3.read('locks/cohorts.json')+c.read('COHORT_MANIFEST.json')+past
    rows=[];man=[];ref=[];build=[]
    for ds in DS:
        raw=p.raw(ds);df=p.wiki_index().reset_index() if ds=='wiki' else p.assets()[1].rename(columns={'e_idx':'query','u':'source','i':'destination','ts':'time'})
        hist=pd.read_csv(p.P/('tables/queries.csv' if ds=='wiki' else 'tables/reddit_queries.csv'))
        used=set(hist['query'])|{r['query'] for r in prior if r['dataset']==ds};pairs=set(zip(hist.source,hist.destination))|{(r['source'],r['destination']) for r in prior if r['dataset']==ds}
        for r in past:
            if r['dataset']==ds and r['split']!='test':
                rows.append(dict(r,split='dev'));man.append(dict(dataset=ds,query=r['query'],pools=enroll5.pools()[ds,r['query']]))
        bank=np.random.default_rng(60061).permutation(df['query'].iloc[:int(.62*len(df))])[:4*4096].reshape(4,-1)
        for j,window in enumerate(np.array_split(np.arange(int(.75*len(df)),len(df)),24)):
            phase='select' if j<4 else 'prune' if j<8 else 'test'
            for ix in window[len(window)//3:]:
                v=df.iloc[ix];q=int(v['query']);pair=int(v.source),int(v.destination)
                if q in used or pair in pairs:continue
                if ds=='wiki':
                    _,ar,_=p.native.query_structure(q);ev=np.r_[ar['edges1'].ravel(),ar['edges2'].ravel()]
                else:
                    finder=p.assets()[0].ngh_finder;nn,ev,tt=finder.get_temporal_neighbor(np.array(pair),np.repeat(v.time,2),10);ev=np.r_[ev.ravel(),finder.get_temporal_neighbor(nn.ravel(),tt.ravel(),10)[1].ravel()]
                if len(set(ev)-{0})<12:continue
                rng=np.random.default_rng([661,q]);rows.append(dict(dataset=ds,query=q,source=pair[0],destination=pair[1],time=float(v.time),batch=int(v.batch) if ds=='wiki' else -1,window=j,split=phase,fit_ids=rng.permutation(bank[0])[:160].tolist(),eval_ids=rng.permutation(bank[1+['select','prune','test'].index(phase)])[:1200].tolist()))
                used.add(q);pairs.add(pair);break
            else:raise ValueError('No eligible fresh query')
    put('locks/cohorts.json',rows);census5.OUT=ROOT
    with ProcessPoolExecutor(8) as ex:
        for summary,m in ex.map(census5.run_one,[r for r in rows if r['split']!='dev']):man.append(m);build.append(summary)
    put('locks/pools.json',man);table('census.csv',build)
    original=old.read('REFERENCE_MANIFEST.json');prior_refs={(r['dataset'],r['query']):r for r in original}
    for ds in DS:
        raw=p.raw(ds);dsrows=[r for r in rows if r['dataset']==ds];prev=[r for r in past if r['dataset']==ds];allfit=dsrows+prev
        exclude={e for r in allfit for e in r['fit_ids']}|{e for r in original if r['dataset']==ds for e in r['unseen']}
        bank=np.vstack([exclusion_bank(ds),raw[list(exclude)],*[np.asarray(raw[r['fit_ids']],float).mean(0)[None] for r in allfit]])
        for phase in ['dev','select','prune','test']:
            used=[]
            for r in dsrows:
                if r['split']!=phase:continue
                q=r['query']
                if phase=='dev': ref.append(prior_refs[ds,q]);continue
                cc=np.unique(np.array(pools()[ds,q]['72']['cols'])%172);seen={canonical(np.asarray(raw[r['fit_ids']],float).mean(0)[cc])};fit=[];unseen=[]
                for e in r['fit_ids']:
                    h=canonical(raw[e,cc])
                    if h not in seen:fit.append(e);seen.add(h)
                    if len(fit)==24:break
                seen.update(canonical(v) for v in bank[:,cc])
                for e in r['eval_ids']:
                    h=canonical(raw[e,cc])
                    if h not in seen:unseen.append(e);seen.add(h)
                    if len(unseen)==8:break
                assert len(fit)==24 and len(unseen)==8
                ref.append(dict(dataset=ds,query=q,fit=fit,unseen=unseen));used+=unseen
            if used:bank=np.vstack([bank,raw[used]])
    put('locks/references.json',ref);put('locks/models.json',old.read('CHECKPOINT_MANIFEST.json'))
def qualify():
    init();model=get('locks/models.json')
    for m in [*model['wikipedia'].values(),model['reddit']]:assert c.digest(m['path'])==m['sha256']
    assert all(c.digest(old.P4/'source'/n)==h for n,h in c.read('locks/freeze.json')['source'].items())
    result=[]
    for ds in DS:
        sd=11 if ds=='wiki' else 0
        for record in old.read('tables/reproduction.json'):
            if record['dataset']!=ds or record['method']=='P3':continue
            cls=old.TemporalFeatureExplainerP4 if record['method']=='P4' else old.TemporalFeatureExplainerP2
            assert cls(ds,sd,8).explain(record['query'])['selected_features']==record['features']
        r=next(r for r in get('locks/cohorts.json') if r['dataset']==ds and r['split']=='dev')
        for d in [72,1152]:
            g=game(r,sd,d);kk=np.arange(8);x=g.points([kk],[0])[0];direction=np.zeros_like(x)
            direction[g.cols]=np.random.default_rng(616).normal(size=d);direction/=np.linalg.norm(direction)
            tol=1e-8 if ds=='wiki' else 2e-5
            parity=max(abs(g.value(np.stack([x,g.x]))-np.array([g.value(x[None])[0],g.y])))
            endpoints=max(abs(g.evaluate([range(d)],[0,1,2])[0]-g.y))
            for name in ['P2','P4']:
                ss,*_=run5.wrap(g,8,name);oldfolder=P5/f'runs/dev/{ds}_{r["query"]}_{sd}_{d}/selections.json'
                if oldfolder.exists():assert sorted(ss)==sorted(json.loads(oldfolder.read_text())[name+'.8'])
            for tag,point in [('factual',g.x),('retained',x)]:
                v=g.grad(point[None])[0]@direction;errors=[]
                for eps in ([1e-3,1e-4,1e-5] if ds=='wiki' else [.1,.03,.01]):
                    hi,lo=g.value(np.stack([point+eps*direction,point-eps*direction]));fd=(hi-lo)/(2*eps);errors.append(abs(fd-v));result.append(dict(dataset=ds,query=r['query'],d=d,state=tag,eps=eps,fd=fd,analytic=v,error=errors[-1],batch=parity,endpoint=endpoints))
                assert min(errors)<(2e-6 if ds=='wiki' else 3e-4)
            cold=max(c.nativecheck(g,g.points([kk],[0],keep)[0]) for keep in [True,False]);assert max(cold,parity,endpoints)<tol
            result[-1]['cold']=cold
        # Reproduce the saved large P5 confirmation masks on an independent historical game.
        rr=next(rr for rr in old.read('QUERY_COHORTS.json') if rr['dataset']==ds and rr['split']=='test')
        enroll5.refs=lambda: {(x['dataset'],x['query']):x for x in old.read('REFERENCE_MANIFEST.json')}
        gg=enroll5.load_game(rr,sd,enroll5.pools()[ds,rr['query']]['1152']);truth=old.read(f'runs/test/{ds}_{rr["query"]}_{sd}_1152/selections.json')
        for name in ['P2','P4']:assert sorted(run5.wrap(gg,8,name)[0])==sorted(truth[name+'.8'])
    table('qualification.csv',result);node('G0','ADVANCE','Both released algorithms reproduced on small and large games. Native cold interventions, batch parity, endpoints and retained/factual derivatives passed. Cohorts and donors locked.',['locks','tables/qualification.csv'])
if __name__=='__main__':enroll();qualify()
