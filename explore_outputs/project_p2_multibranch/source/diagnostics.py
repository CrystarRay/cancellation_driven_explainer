from search import *
from itertools import combinations
from validate_native import full_logit,empty,replay_step
def depth(rec):
    native.queries=wiki_index;q=rec['query'];row,a,needed=native.query_structure(q)
    groups,msg,idx,h,p,t,ev,heads=native.schedule();b=rec['batch']
    sinks=np.concatenate([heads[b][a['nodes'+str(l)]] for l in (0,1,2)])
    direct=set(np.r_[a['edges1'].ravel(),a['edges2'].ravel()])
    ans=[]
    for e in rec['events']:
        lo=np.full(len(needed),99999);hi=np.full(len(needed),-99999)
        for ix in range(b):
            s=np.arange(idx[ix],idx[ix+1])[needed[idx[ix]:idx[ix+1]]]
            lo[s]=np.minimum(lo[h[s]],lo[p[s]])+1;hi[s]=np.maximum(hi[h[s]],hi[p[s]])+1
            at=s[ev[s]==e];lo[at]=1;hi[at]=np.maximum(hi[at],1)
        real=hi[sinks]>=1;deep=int(hi[sinks][real].max()) if real.any() else 0
        ans.append(dict(query=q,event=e,direct=e in direct,memory=bool(real.any()),min_depth=0 if e in direct else int(lo[sinks].min()),max_depth=deep))
    return ans
def nativecheck(g,values):
    rec=g.rec;ev=g.events
    if rec['dataset']=='wiki':
        net=g.fn.net;groups=native.schedule()[0];earliest=min(wiki_index().loc[list(ev)].batch)
        with torch.no_grad():
            mem,last=empty(net)
            for group in groups[:int(earliest)]:mem,last=replay_step(net,mem,last,group)
            v,s=full_logit(net,groups,(mem,last,int(earliest)),rec['batch'],rec,ev,torch.tensor(values),slow=True)
    else:
        net=g.fn.net;original=net.edge_raw_embed[list(ev)].clone()
        try:
            net.edge_raw_embed[list(ev)]=torch.tensor(values).reshape(-1,172).float();v=g.fn.original()
        finally:net.edge_raw_embed[list(ev)]=original
    residual=abs(v-g.value(values[None])[0]);assert residual<(1e-8 if rec['dataset']=='wiki' else 1e-4)
    return residual
def run(ds):
    dsrows=[r for r in queries() if r['dataset']==ds and r['split']=='dev'];pairs=[];batch=[];dep=[];mask=[]
    for ix,rec in enumerate(dsrows):
        g=game(rec,11 if ds=='wiki' else 0)
        paired=[(24*a+i,24*a+i+1) for a in range(3) for i in [0,5,10]]
        paired += [(24*a+i,24*b+i) for a,b in combinations(range(3),2) for i in [1,6,11]]
        cols=sorted(set(np.ravel(paired)));single=dict(zip(cols,g.y-g.evaluate([[i] for i in cols],[0],False).ravel()))
        d=g.y-g.evaluate(paired,[0],False).ravel()
        for (a,b),effect in zip(paired,d):
            pairs.append(dict(dataset=ds,query=g.fn.query,a=a,b=b,within=a//24==b//24,single_a=single[a],single_b=single[b],joint=effect,interaction=single[a]+single[b]-effect))
        sets=[np.random.default_rng([i,g.fn.query]).choice(g.n,8,False) for i in range(6)]
        x=g.points(sets,[0,1,2]);t=time.perf_counter();y1=np.array([g.value(w[None])[0] for w in x]);t1=time.perf_counter()-t
        t=time.perf_counter();y2=g.value(x);t2=time.perf_counter()-t
        err=max(abs(y1-y2));assert err<(1e-8 if ds=='wiki' else 1e-4)
        t=time.perf_counter();cold=nativecheck(g,x[0]);t3=time.perf_counter()-t
        batch.append(dict(dataset=ds,query=g.fn.query,serial=t1,batched=t2,parity=err,cold_native_error=cold,prefix_mutable_seconds=t3))
        if ds=='wiki':dep.extend(depth(rec))
        for seed in (0,1):
            s,info=continuous(g,8,[0,1,2],seed);hard=max(abs(g.evaluate([s],[0,1,2])[0]-g.y));mask.append(dict(dataset=ds,query=g.fn.query,seed=seed,hard=hard,soft=info['final_soft'],mask=json.dumps(s.tolist())))
    for key,data in [('pairs',pairs),('batching',batch),('depths',dep),('maskround',mask)]:
        if data:pd.DataFrame(data).to_csv(ROOT/f'tables/{key}_{ds}.csv',index=False)
if __name__=='__main__':run(sys.argv[1])
