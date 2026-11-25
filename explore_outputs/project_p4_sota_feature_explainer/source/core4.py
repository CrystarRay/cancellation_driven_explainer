from pathlib import Path
import json,sys,time,resource,hashlib,os
OUT=Path(__file__).resolve().parents[1]
P3=OUT.parent/'project_p3_balanced_explainer'
sys.path.insert(0,str(P3/'source'))
import common3 as c3,run3,solver3
from common3 import p,np,pd,torch,old,K,open_game,qualify,nativecheck,digest
from dataclasses import dataclass,asdict,replace
from itertools import combinations
from functools import lru_cache
def save(path,obj):c3.write(OUT/path,obj)
def read(path):return c3.read(OUT/path)
def table(path,rows):pd.DataFrame(rows).to_csv(OUT/'tables'/path,index=False)
def node(key,decision,question,result,nextnode,**kw):
    path='RESEARCH_STATE.json';d=read(path) if (OUT/path).exists() else {}
    d[key]=dict(decision=decision,hypothesis=question,result=result,next=nextnode,**kw);save(path,d)
    (OUT/'RESEARCH_TREE.md').write_text('# Executed P4 research tree\n\n'+'\n\n'.join(f"**{n} · {s['decision']}**  {s['result']}" for n,s in d.items())+'\n')
def enroll():
    prior=p.queries()+c3.read('locks/cohorts.json');result=[]
    for ds in ('wiki','reddit'):
        hist=pd.read_csv(p.P/('tables/queries.csv' if ds=='wiki' else 'tables/reddit_queries.csv'))
        ids=set(hist['query'])|{r['query'] for r in prior if r['dataset']==ds}
        links=set(zip(hist.source,hist.destination))|{(r['source'],r['destination']) for r in prior if r['dataset']==ds}
        df=p.wiki_index().reset_index().sort_values('query') if ds=='wiki' else p.assets()[1].rename(columns={'e_idx':'query','u':'source','i':'destination','ts':'time'})
        p.native.queries=p.wiki_index;bank=np.random.default_rng(46380).permutation(df['query'].iloc[:int(.62*len(df))])[:14336].reshape(7,-1)
        phases=['qual','dev','select','combine','prune','test'];sequence=np.repeat(phases,[1,4,4,3,4,12])
        for i,(phase,win) in enumerate(zip(sequence,np.array_split(np.arange(int(.76*len(df)),len(df)),len(sequence)))):
            for tix in win[len(win)*3//7:]:
                z=df.iloc[tix];q=int(z['query']);u,v,t=int(z.source),int(z.destination),float(z.time)
                if q in ids or (u,v) in links:continue
                if ds=='wiki':
                    _,tree,m=p.native.query_structure(q);direct=list(dict.fromkeys(int(e) for e in tree['edges2'][:,::-1].T.ravel() if e));visible=set(np.r_[tree['edges1'].ravel(),tree['edges2'].ravel()])
                    hidden=list(dict.fromkeys(int(e) for e in p.native.schedule()[6][:len(m)][m][::-1] if e not in visible))
                    if len(direct)<2 or not hidden:continue
                    pool=hidden[3*(i%4):3*(i%4)+3] or hidden[:1];ev=direct[:2]+[min(pool,key=lambda e:p.native.cone(q,(e,))[-1])];batch=int(z.batch)
                else:
                    ed=p.assets()[0].ngh_finder.get_temporal_neighbor(np.array([u,v]),np.repeat(t,2),10)[1]
                    ev=list(dict.fromkeys(int(e) for e in ed[:,::-1].T.ravel() if e))[:3];batch=-1
                    if len(ev)<3:continue
                rng=np.random.default_rng([44119,q]);cols=np.concatenate([172*j+np.random.default_rng([6301,e]).permutation(172)[:24] for j,e in enumerate(ev)])
                result.append(dict(dataset=ds,query=q,source=u,destination=v,time=t,batch=batch,events=ev,cols=cols,split=str(phase),fit_ids=rng.permutation(bank[0])[:160],eval_ids=rng.permutation(bank[1+phases.index(phase)])[:512]))
                ids.add(q);links.add((u,v));break
            else:raise RuntimeError((ds,phase))
    save('COHORT_MANIFEST.json',result)
def game(rec,seed,width=72):
    if width==96:
        rec=dict(rec,cols=np.concatenate([172*j+np.random.default_rng([6301,e]).permutation(172)[:32] for j,e in enumerate(rec['events'])]).tolist())
    g=open_game(rec,seed)
    if width<72:
        pool=g.cols.copy();var=g.refs[:25,pool].var(0);ix=[]
        for j in range(3):
            block=np.flatnonzero(pool//172==j);ix.extend(block[np.argsort(-var[block],kind='stable')[:width//3+int(j<width%3)]])
        cols=pool[ix];refs=np.tile(g.x,(25,1));refs[:,cols]=g.refs[:,cols]
        ids=g.ids;g=p.Game(g.fn,cols,refs);g.ids=ids;g.rec=dict(rec,cols=cols.tolist());g.fn.ref=torch.tensor(refs[0].copy())
    return g
def add_withheld(g):
    rows=list(g.refs);ids=list(g.ids);seen={v[g.cols].tobytes() for v in rows};arr=p.raw(g.rec['dataset'])
    for e in g.rec['eval_ids']:
        x=g.x.copy();x[g.cols]=arr[e,g.cols%172];h=x[g.cols].tobytes()
        if h in seen:continue
        seen.add(h);rows.append(x);ids.append(int(e))
        if len(ids)==33:break
    if len(ids)<=25:raise ValueError('No disjoint empirical evaluation support')
    g.refs=np.array(rows);g.dx=g.x-g.refs;g.ids=ids
    return [0,1,2,*range(25,len(ids))]
def stats(y,keep,remove):
    err=abs(y-keep);s=1 if y>=0 else -1;dr=y-remove;out=err[3:];nt=max(1,int(np.ceil(len(out)*.25)))
    return dict(panel=err[:3].mean(),worst=err[:3].max(),unseen=out.mean(),tail=np.sort(out)[-nt:].mean(),out_worst=out.max(),out_var=out.var(),suppression=(s*dr[:3]).mean(),absolute=abs(dr[:3]).mean(),minimum=(s*dr[:3]).min())
def qualification():
    from explainer_p import TemporalFeatureExplainer
    from explainer_p3 import TemporalFeatureExplainerP3
    archive=[]
    for ds,q1,q2,q3,seed in [('wiki',134655,140355,143165,11),('reddit',577884,587619,596311,0)]:
        label='wikipedia' if ds=='wiki' else ds
        for lab,call,oldfile in [('P',lambda:TemporalFeatureExplainer(seed,8,dataset=label).explain(q1),p.P/f'traces/api_{label}_{q1}.json'),('P2',lambda:c3.TemporalFeatureExplainerP2(ds,seed,8).explain(q2),c3.P2/f'examples/{ds}_{q2}_{seed}.json'),('P3',lambda:TemporalFeatureExplainerP3(ds,seed,8).explain(q3),P3/f'examples/{ds}_{q3}.json')]:
            expected=json.loads(oldfile.read_text());ex=call();assert ex['selected_features']==expected['selected_features']
            archive.append(dict(dataset=ds,method=lab,query=ex['query_id'],selected=ex['selected_features']))
    save('tables/reproductions.json',archive)
    checks=[]
    for rec in [r for r in read('COHORT_MANIFEST.json') if r['split']=='qual']:
        ds=rec['dataset'];g=game(rec,11 if ds=='wiki' else 0);qc=qualify(g)
        x=g.points([range(8)],[1])[0];cold=nativecheck(g,x);tol=1e-8 if ds=='wiki' else 1e-4
        assert np.max(abs(g.evaluate([range(g.n)],[0,1,2])-g.y))<tol
        assert np.max(abs(g.evaluate([[]],[0,1,2])-g.value(g.refs[:3])))<tol
        ww=g.points([range(8),range(4)],[0,1,2]);t=time.perf_counter();a=np.array([g.value(w[None])[0] for w in ww]);serial=time.perf_counter()-t
        t=time.perf_counter();b=g.value(ww);bat=time.perf_counter()-t;assert max(abs(a-b))<tol
        checks.append(dict(dataset=ds,query=rec['query'],cold_error=cold,serial=serial,batch=bat,parity=max(abs(a-b)),**qc))
    model=c3.read('locks/models.json')
    for m in [*model['wikipedia'].values(),model['reddit']]:assert digest(m['path'])==m['sha256']
    save('CHECKPOINT_MANIFEST.json',model);save('tables/qualification.json',checks)
    node('G0','ADVANCE','Frozen historical interventions and archived explainers reproduce.','Six archived selections reproduced. Fresh native parity, derivatives and endpoints passed.','exact enumeration',evidence=checks)
if __name__=='__main__':enroll();qualification()
