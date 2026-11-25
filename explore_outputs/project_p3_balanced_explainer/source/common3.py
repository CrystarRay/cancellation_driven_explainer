"""P3 uses the immutable Project P2 native evaluator and its original event namespace."""
import sys, json, time, hashlib, resource
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]
P2=OUT.parent/'project_p2_multibranch'
sys.path.insert(0,str(P2/'source'))
import base as p
from base import np,pd,torch
import search as old
from runner_p2 import existing,ranked
from foundation import qualify
import importlib.util
spec=importlib.util.spec_from_file_location('p2_native_checks',P2/'source'/'diagnostics.py');checks=importlib.util.module_from_spec(spec);spec.loader.exec_module(checks);nativecheck=checks.nativecheck
from explainer_p2 import TemporalFeatureExplainerP2
K=(4,8,16,32)
def write(name,value):
    path=OUT/name
    path.parent.mkdir(exist_ok=True,parents=True)
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(value,default=convert,allow_nan=False,indent=1)+'\n')
def read(name):return json.loads((OUT/name).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def record(node,decision,hypothesis,result,nextnode,**kw):
    filename='RESEARCH_STATE.json'
    d=read(filename) if (OUT/filename).exists() else {}
    d[node]=dict(decision=decision,hypothesis=hypothesis,result=result,next=nextnode,**kw)
    write(filename,d)
    (OUT/'RESEARCH_TREE.md').write_text('# P3 execution record\n\n'+'\n\n'.join(f"**{k} · {v['decision']}**  {v['result']} Next step is {v['next']}." for k,v in d.items())+'\n')
def enrollment():
    prev=p.queries();prior=pd.read_csv(p.P/'tables/queries.csv');rr=pd.read_csv(p.P/'tables/reddit_queries.csv');records=[]
    for ds,df0 in [('wiki',prior),('reddit',rr)]:
        df=p.wiki_index().reset_index().sort_values('query') if ds=='wiki' else p.assets()[1].rename(columns={'e_idx':'query','u':'source','i':'destination','ts':'time'})
        p.native.queries=p.wiki_index
        used=set(df0['query'])|{r['query'] for r in prev if r['dataset']==ds}
        links=set(zip(df0.source,df0.destination))|{(r['source'],r['destination']) for r in prev if r['dataset']==ds}
        bank=np.random.default_rng(91483).permutation(df['query'].iloc[:int(.63*len(df))])[:6144].reshape(8,-1)
        phases=['qual']+['dev']*5+['tournament']*4+['combine']*3+['prune']*4+['test']*14
        for i,(phase,win) in enumerate(zip(phases,np.array_split(np.arange(int(.74*len(df)),len(df)),len(phases)))):
            for j in win[len(win)//2:]:
                row=df.iloc[j];q=int(row['query']);u,v,t=int(row.source),int(row.destination),float(row.time)
                if q in used or (u,v) in links:continue
                if ds=='wiki':
                    _,tree,m=p.native.query_structure(q);direct=list(dict.fromkeys(int(e) for e in tree['edges2'][:,::-1].T.ravel() if e));visible=set(np.r_[tree['edges1'].ravel(),tree['edges2'].ravel()])
                    ev=p.native.schedule()[6][:len(m)][m];hidden=list(dict.fromkeys(int(e) for e in ev[::-1] if e not in visible))
                    if len(direct)<2 or not hidden:continue
                    cand=hidden[i%3*4:i%3*4+4] or hidden[:1];events=direct[:2]+[min(cand,key=lambda e:p.native.cone(q,(e,))[-1])];batch=int(row.batch)
                else:
                    _,ed,_=p.assets()[0].ngh_finder.get_temporal_neighbor(np.array([u,v]),np.repeat(t,2),10)
                    events=list(dict.fromkeys(int(e) for e in ed[:,::-1].T.ravel() if e))[:3];batch=-1
                    if len(events)<3:continue
                order=np.random.default_rng([9148,q]);eid=1+['qual','dev','tournament','combine','prune','test'].index(phase)
                cols=np.concatenate([172*n+np.random.default_rng([6301,e]).permutation(172)[:24] for n,e in enumerate(events)])
                records.append(dict(dataset=ds,split=phase,query=q,source=u,destination=v,time=t,batch=batch,events=events,cols=cols,fit_ids=order.permutation(bank[0])[:160],eval_ids=order.permutation(bank[eid])[:160]))
                links.add((u,v));used.add(q);break
            else:raise RuntimeError((phase,i))
    write('locks/cohorts.json',records)
def open_game(rec,seed):
    g=p.game(rec,seed);g.fn.ref=torch.from_numpy(g.refs[0].copy());return g
def floor(ds):return .001 if ds=='wiki' else .003
def state_g0():
    import shutil
    shutil.copyfile(P2/'locks/models.json',OUT/'locks/models.json')
    rows=[]
    for ds,q,seed in [('wiki',140355,11),('reddit',587619,0)]:
        ex=json.loads((P2/f'examples/{ds}_{q}_{seed}.json').read_text());r=TemporalFeatureExplainerP2(ds,seed,ex['feature_budget']).explain(q)
        assert ex['selected_features']==r['selected_features'] and abs(ex['sufficiency_error']-r['sufficiency_error'])<1e-7
        rec=next(x for x in read('locks/cohorts.json') if x['split']=='qual' and x['dataset']==ds)
        g=open_game(rec,seed);qc=qualify(g);s=np.arange(8);z=g.points([s],[0])[0];cold=nativecheck(g,z)
        endpoints=g.evaluate([np.arange(g.n),[]],[0]);tol=1e-8 if ds=='wiki' else 1e-4
        assert abs(endpoints[0,0]-g.y)<tol and abs(endpoints[1,0]-g.value(g.refs[:1])[0])<tol
        xx=g.points([s,s+1],[0,1,2]);start=time.perf_counter();scalar=np.array([g.value(a[None])[0] for a in xx]);serial=time.perf_counter()-start
        start=time.perf_counter();batched=g.value(xx);batch=time.perf_counter()-start;assert max(abs(scalar-batched))<tol
        rows.append(dict(dataset=ds,query=q,new_query=g.fn.query,k=len(s),native_parity=cold,p2_error=r['sufficiency_error'],p2_seconds=r['runtime_seconds'],serial=serial,batch=batch,batch_diff=max(abs(scalar-batched)),**qc))
    write('tables/qualification.json',rows)
    record('G0','ADVANCE','Native replay, signed derivatives and original P2 selection reproduce.','Both archived examples reproduced exactly. New native parity and gradient checks passed.','six development families',metrics=rows,cohorts='locks/cohorts.json',retry=0)
if __name__=='__main__':
    enrollment();state_g0()
