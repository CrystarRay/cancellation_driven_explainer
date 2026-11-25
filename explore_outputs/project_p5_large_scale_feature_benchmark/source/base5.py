from pathlib import Path
import sys,json,hashlib,time,os,resource
from collections import Counter
from functools import lru_cache
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
OUT=Path(__file__).resolve().parents[1]
P4=OUT.parent/'project_p4_sota_feature_explainer'
sys.path.insert(0,str(P4/'source'))
import core4 as c, search4 as s, bench4 as b
from core4 import p,np,pd,torch
from explainer4 import TemporalFeatureExplainerP4
from explainer_p2 import TemporalFeatureExplainerP2
from explainer_p3 import TemporalFeatureExplainerP3
from dataclasses import replace
def read(f):return json.loads((OUT/f).read_text())
def save(f,v):c.c3.write(OUT/f,v)
def tab(f,v):pd.DataFrame(v).to_csv(OUT/'tables'/f,index=False)
def state(k,result):
    f=OUT/'RESEARCH_STATE.json';z=read(f) if f.exists() else {}
    z[k]=dict(result=result,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),protocol=c.digest(OUT/'PROTOCOL.md'));save(f,z)
    (OUT/'RESEARCH_TREE.md').write_text('# Executed benchmark\n\n'+'\n\n'.join(f'**{a}**  {v["result"]}' for a,v in z.items())+'\n')
def init():
    torch.set_num_threads(1);p.native.queries=p.wiki_index;p.native.schedule();p.assets()
DS=['wiki','reddit'];WIDTH={72:(3,24),144:(3,48),288:(6,48),576:(6,96),1152:(12,96)};K=[4,8,16,32]
def cfg(name):return s.Config(**c.read('locks/freeze.json')['configs'][name])
def timeindex(ds):
    return p.wiki_index().time if ds=='wiki' else p.assets()[1].set_index('e_idx').ts
def prepare():
    init();freeze=c.read('locks/freeze.json')
    assert all(c.digest(P4/'source'/f)==h for f,h in freeze['source'].items())
    model=c.read('CHECKPOINT_MANIFEST.json')
    for m in [*model['wikipedia'].values(),model['reddit']]:assert c.digest(m['path'])==m['sha256']
    save('CHECKPOINT_MANIFEST.json',model);out=[]
    for ds,seed,q4,q2,q3 in [('wiki',11,144936,140355,143165),('reddit',0,605754,587619,596311)]:
        jobs=[('P4',TemporalFeatureExplainerP4(ds,seed,8),q4,P4/f'examples/{ds}_{q4}.json'),('P2',TemporalFeatureExplainerP2(ds,seed,8),q2,c.c3.P2/f'examples/{ds}_{q2}_{seed}.json'),('P3',TemporalFeatureExplainerP3(ds,seed,8),q3,c.P3/f'examples/{ds}_{q3}.json')]
        for name,obj,q,ref in jobs:
            t=time.perf_counter();result=obj.explain(q);assert result['selected_features']==json.loads(ref.read_text())['selected_features'];out.append(dict(dataset=ds,method=name,query=q,seconds=time.perf_counter()-t,features=result['selected_features']))
    save('tables/reproduction.json',out)
    prior=p.queries()+c.c3.read('locks/cohorts.json')+c.read('COHORT_MANIFEST.json');rows=[]
    for ds in DS:
        df=p.wiki_index().reset_index() if ds=='wiki' else p.assets()[1].rename(columns={'e_idx':'query','u':'source','i':'destination','ts':'time'})
        hist=pd.read_csv(p.P/('tables/queries.csv' if ds=='wiki' else 'tables/reddit_queries.csv'))
        used=set(hist['query'])|{r['query'] for r in prior if r['dataset']==ds}
        pairs=set(zip(hist.source,hist.destination))|{(r['source'],r['destination']) for r in prior if r['dataset']==ds}
        bank=np.random.default_rng(520061).permutation(df['query'].iloc[:int(.62*len(df))])[:16000].reshape(4,-1)
        for j,window in enumerate(np.array_split(np.arange(int(.75*len(df)),len(df)),28)):
            ph='qual' if j==0 else 'dev' if j<4 else 'test'
            for i in window[len(window)//2:]:
                v=df.iloc[i];q=int(v['query']);pair=(int(v.source),int(v.destination))
                if q in used or pair in pairs:continue
                if ds=='reddit':
                    a=p.assets()[0].ngh_finder;nb,ed,ts=a.get_temporal_neighbor(np.array(pair),np.repeat(v.time,2),10);extra=a.get_temporal_neighbor(nb.ravel(),ts.ravel(),10)[1]
                    if len(set(np.r_[ed.ravel(),extra.ravel()])-{0})<12:continue
                else:
                    _,ar,needed=p.native.query_structure(q)
                    if len(set(np.r_[ar['edges1'].ravel(),ar['edges2'].ravel()])-{0})<12:continue
                rng=np.random.default_rng([521,q])
                rows.append(dict(dataset=ds,query=q,source=pair[0],destination=pair[1],time=float(v.time),batch=int(v.batch) if ds=='wiki' else -1,split=ph,window=j,fit_ids=rng.permutation(bank[0])[:160],eval_ids=rng.permutation(bank[{'qual':1,'dev':2,'test':3}[ph]])[:1024]))
                pairs.add(pair);used.add(q);break
            else:raise RuntimeError((ds,ph,j))
    save('QUERY_COHORTS.json',rows);save('locks/foundation.json',dict(p4=freeze['source'],policy=freeze['configs']['P4'],protocol=c.digest(OUT/'PROTOCOL.md'),queries=c.digest(OUT/'QUERY_COHORTS.json')))
    state('G0','Released P4, P2 and P3 reproduced on each dataset. Four checkpoint hashes verified; 56 targets locked before functional measurement.')
if __name__=='__main__':prepare()
