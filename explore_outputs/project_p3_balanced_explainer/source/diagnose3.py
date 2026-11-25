"""Development-only residual, interaction and aggregate-budget discrimination tests."""
from control3 import *
from itertools import combinations
def main():
    pairs=[];sched=[];depth=[];extras=[]
    for ds in ['wiki','reddit']:
        recs=[r for r in read('locks/cohorts.json') if r['dataset']==ds and r['split']=='dev']
        for rec in recs:
            seed=11 if ds=='wiki' else 0;folder=OUT/f"runs/dev/{ds}_{rec['query']}_{seed}";g=open_game(rec,seed)
            si=np.load(folder/'singletons.npy')[0];edge_pairs=[(24*a+i,24*a+i+1) for a in range(3) for i in (0,8,16)]+[(a*24+i,b*24+i) for a,b in combinations(range(3),2) for i in (2,10,18)]
            joint=g.y-g.evaluate(edge_pairs,[0],False).ravel()
            for (i,j),v in zip(edge_pairs,joint):
                pairs.append(dict(dataset=ds,query=g.fn.query,event_a=g.events[i//24],event_b=g.events[j//24],feature_a=int(g.cols[i]%172),feature_b=int(g.cols[j]%172),within=i//24==j//24,single=si[i]+si[j],joint=v,interaction=si[i]+si[j]-v))
            if ds=='wiki':depth.extend(checks.depth(rec))
            traces=read(folder/'traces.json');sets={};pilots={}
            for k in K:
                tr=traces[f'A_hard.{k}']['trace']
                for stage in [0,1,2]:
                    sub=[z for z in tr if z['stage']<=stage];h=sub[sub[-1]['incumbent']];sets[k,stage]=h['mask']
                    e=np.mean(abs(g.y-np.asarray(h['keep_logits'])));s=np.min(np.sign(g.y)*(g.y-np.asarray(h['remove_logits'])))
                    if stage==0:pilots[k]=e+max(0,floor(ds)-s)
            from run3 import verify,metrics
            keys,keep,rm,_,_=verify(g,sets)
            for (k,j),ss in sets.items():
                i=keys.index(tuple(sorted(ss)));sched.append(dict(dataset=ds,query=g.fn.query,k=k,depth=j,priority=pilots[k],**metrics(g.y,keep[i],rm[i],floor(ds))))
            for k in K:
                inp=np.load(folder/'native.npz');m=traces[f'E_mask.{k}']['details']['mask'];df=pd.read_csv(folder/'metrics.csv')
                a=df[(df.k==k)&(df.method=='E_mask')].iloc[0];b=df[(df.k==k)&(df.method=='E_seed2')].iloc[0]
                # The mask optimized two fitting scenarios. Compare rounding on those same scenarios.
                rounded=np.mean(abs(inp['y']-inp['keep'][int(a['index']),:2]));soft=np.array(m['soft'])
                mm=inp['masks'][int(a['index'])];nn=inp['masks'][int(b['index'])]
                extras.append(dict(dataset=ds,query=g.fn.query,k=k,continuous=m['continuous_error'],rounded=rounded,seed_jaccard=sum(mm&nn)/sum(mm|nn),saturation=np.mean((soft<1e-8)|(soft>1-1e-8))))
    table('interactions',pd.DataFrame(pairs));table('memory_depths',pd.DataFrame(depth));table('mask_diagnostics',pd.DataFrame(extras));table('search_prefixes',pd.DataFrame(sched))
    d=pd.DataFrame(sched);out=[]
    for (ds,k),z in d.groupby(['dataset','k']):
        priority=z.drop_duplicates('query').sort_values('priority')['query'].tolist()
        for policy,stages in [('fixed',[1]*5),('adaptive',[0,0,1,2,2]),('random',np.random.default_rng(k).permutation([0,0,1,2,2]))]:
            for q,j in zip(priority,stages):
                row=z[(z['query']==q)&(z.depth==j)].iloc[0].to_dict()
                trace=read(OUT/f"runs/dev/{ds}_{q}_{11 if ds=='wiki' else 0}/traces.json")[f'A_hard.{k}']['trace']
                out.append(dict(policy=policy,worlds=max(x['worlds'] for x in trace if x['stage']<=j),**row))
    table('allocation',pd.DataFrame(out))
    models=read('locks/models.json');items=[*models['wikipedia'].values(),models['reddit']]
    for item in items:assert digest(item['path'])==item['sha256']
    write('tables/checkpoint_verification.json',{x['path']:x['sha256'] for x in items})
if __name__=='__main__':main()
