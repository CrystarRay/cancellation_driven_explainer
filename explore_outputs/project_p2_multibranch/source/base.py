from pathlib import Path
import sys,json,time,hashlib,resource
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'sota_feature_explainer_research'
sys.path.insert(0,str(P/'source'))
from game_p import Game,np,pd,torch,expit,BUDGETS
from p_core import native,s4,baseline,sha
from serve_p import wiki_index
from reddit_p import assets,Tree,MODEL,DATA
from selection_p import top,descend,greedy,exchanges,surrogate_bank
from anchored_p import adaptive
def dump(path,value):
    path=ROOT/path;path.parent.mkdir(parents=True,exist_ok=True)
    def plain(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(value,default=plain,allow_nan=False,indent=2)+'\n')
def load(path):return json.loads((ROOT/path).read_text())
def state(key,decision,**kw):
    path=ROOT/'RESEARCH_STATE.json';d=json.loads(path.read_text()) if path.exists() else {}
    d[key]=dict(decision=decision,**kw);dump(path,d)
    (ROOT/'RESEARCH_TREE.md').write_text('# P2 decision record\n\n'+'\n\n'.join(f"**{k} · {v['decision']}**  {v.get('result','')} {v.get('diagnosis','')} Next: {v.get('next','')}" for k,v in d.items())+'\n')
class RedditThree:
    def __init__(self,record):
        self.net,_=assets();self.query=record['query'];self.seed=0;self.events=tuple(record['events'])
        self.nodes=np.array([record['source'],record['destination']]);self.times=np.repeat(record['time'],2)
        self.tree=Tree(self.net,self.nodes,self.times,2,self.events)
        self.x=self.net.edge_raw_embed[list(self.events)].detach().flatten().double()
        self.native=self.original();self.n_commits=0;self.n_updates=0
    def original(self):return float(self.net(self.nodes[:1],self.nodes[1:],self.times[:1])[0])
    def __call__(self,x):
        dx=(x-self.x).float().reshape(-1,len(self.events),172)
        h=self.tree.eval(torch.cat([dx[:,:1]*0,dx],1))
        return self.net.affinity_score(h[:,0],h[:,1]).flatten().double()
def raw(dataset):
    if dataset=='wiki':return native.net_record(11)[0].edge_raw_features.detach().numpy()
    return assets()[0].edge_raw_embed.detach().numpy()
@lru_cache(None)
def queries():return load('locks/queries.json')
def reference_rows(rec,x,with_test):
    # A separate random stream and disjoint ID buckets for fitting, development,
    # pruning and confirmation references. Sampling uses feature values only.
    arr=raw(rec['dataset']);cols=np.array(rec['cols']);q=rec['query']
    width=arr.shape[1];local=cols%width;ne=len(rec['events'])
    base=rec['fit_ids'];obs=x.reshape(ne,width);fit=np.array(arr[base],dtype=float)
    ref=fit.mean(0);idx=[-1];vectors=[ref];seen={tuple(ref[local])}
    def add(ids,count):
        for e in ids:
            row=arr[e];key=tuple(row[local])
            if key in seen:continue
            seen.add(key);vectors.append(row);idx.append(int(e))
            if len(idx)==count:return
        raise ValueError(('Not enough distinct donors',q,count))
    add(base,25)
    if with_test:add(rec['eval_ids'],33)
    vals=np.tile(x,(len(idx),1));vals[:,cols]=np.array(vectors)[:,local]
    return vals,idx
def game(rec,seed,with_test=False):
    if rec['dataset']=='wiki':
        native.queries=wiki_index
        fn=native.get_context(seed,rec['query'],tuple(rec['events']))
    else:fn=RedditThree(rec)
    rr,ids=reference_rows(rec,fn.x.numpy(),with_test);g=Game(fn,rec['cols'],rr)
    g.ids=ids;g.rec=rec;return g
def enrollment():
    result=[];prior=pd.read_csv(P/'tables/queries.csv')
    for dataset,counts,start in [('wiki',[5,3,4,18],.77),('reddit',[5,3,4,14],.76)]:
        if dataset=='wiki':
            df=wiki_index().reset_index().sort_values('query');native.queries=wiki_index
            priorq=set(prior['query'])|set(pd.read_csv(P/'tables/donors.csv').event)|{156455}
            prev=set(zip(prior.source,prior.destination))
        else:
            _,df=assets();df=df.rename(columns=dict(e_idx='query',u='source',i='destination',ts='time'))
            p=pd.read_csv(P/'tables/reddit_queries.csv');priorq=set(p['query'])|{666145};prev=set(zip(p.source,p.destination))
        train=df.iloc[:int(.65*len(df))]['query'].to_numpy();rng=np.random.default_rng(5211)
        bank=rng.permutation(train)[:4096].reshape(8,-1)
        for i,window in enumerate(np.array_split(np.arange(int(start*len(df)),len(df)),sum(counts))):
            split=['dev','combine','prune','test'][int(np.searchsorted(np.cumsum(counts),i,side='right'))]
            for j in window[len(window)//3:]:
                row=df.iloc[j];q=int(row['query']);u=int(row.source);v=int(row.destination);t=float(row.time)
                if q in priorq or (u,v) in prev:continue
                if dataset=='wiki':
                    _,a,needed=native.query_structure(q);ed=a['edges2'];direct=list(dict.fromkeys(int(e) for e in ed[:,::-1].T.ravel() if e))
                    # Recurrent-only source: scan native causal updates backwards; choose a bounded-cost donor.
                    ev=native.schedule()[6][:len(needed)][needed];pool=list(dict.fromkeys(map(int,ev[::-1])))
                    visible=set(a['edges1'].ravel())|set(ed.ravel())
                    recurrent=[e for e in pool if e not in visible and e not in priorq];direct=[e for e in direct if e not in priorq]
                    if len(direct)<2 or not recurrent:continue
                    candidates=recurrent[(i%3)*4:(i%3)*4+4] or recurrent[:4]
                    third=min(candidates,key=lambda e:native.cone(q,(e,))[-1])
                    events=direct[:2]+[third];batch=int(row.batch)
                else:
                    _,ed,_=assets()[0].ngh_finder.get_temporal_neighbor(np.array([u,v]),np.repeat(t,2),10)
                    events=list(dict.fromkeys(int(e) for e in ed[:,::-1].T.ravel() if e and e not in priorq))[:3]
                    if len(events)<3:continue
                    batch=-1
                cols=np.concatenate([n*172+np.random.default_rng([6301,e]).permutation(172)[:24] for n,e in enumerate(events)])
                splitid=['dev','combine','prune','test'].index(split)
                order=np.random.default_rng([267,q])
                result.append(dict(dataset=dataset,split=split,query=q,source=u,destination=v,time=t,batch=batch,events=events,cols=cols.tolist(),fit_ids=order.permutation(bank[0])[:160].tolist(),eval_ids=order.permutation(bank[splitid+1])[:160].tolist()))
                prev.add((u,v));priorq.add(q);break
            else:raise ValueError((dataset,i))
    dump('locks/queries.json',result)
if __name__=='__main__':enrollment()
