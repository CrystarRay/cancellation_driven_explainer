"""Secondary development controls. These runs have no role in selection or freeze."""
from run3 import *
def one_extra(rec):
    g=open_game(rec,11 if rec['dataset']=='wiki' else 0);base=replace(BASE,rounds=1)
    cfgs={'no_refresh':base,'conditional_refresh':replace(base,fresh='conditional'),'always_refresh':replace(base,fresh='always'),
          'single_mean_ref':replace(BASE,panel_size=1,bank=True),'no_bank_mean':BASE,'random_fit':VAR['C_random']}
    out={};rows=[];audit={};ds=rec['dataset'];q=rec['query']
    folder=OUT/f'runs/supplement/{ds}_{q}';folder.mkdir(exist_ok=True,parents=True)
    for k in K:
        for name,cfg in cfgs.items():
            t=time.perf_counter();before=g.counts();s,tr,aux,_=search(g,k,cfg);calls=g.counts()-before
            key=f'{name}.{k}';out[key]=s.tolist();audit[key]=tr;rows.append(dict(dataset=ds,query=q,method=name,k=k,worlds=calls[0],backwards=calls[2],seconds=time.perf_counter()-t))
    # Compare additive and sparse pair-corrected selection using an identical structural
    # list of observed-background pair interventions. Charge all oracle information used.
    irows=pd.read_csv(OUT/'tables/interactions.csv');pairs=irows[(irows.dataset==ds)&(irows['query']==q)]
    si=np.load(OUT/f"runs/dev/{ds}_{q}_{11 if ds=='wiki' else 0}/singletons.npy")[0]
    addresses=[(int(g.events[j//172]),int(j%172)) for j in g.cols]
    ia=np.array([addresses.index((r.event_a,r.feature_a)) for r in pairs.itertuples()]);ib=np.array([addresses.index((r.event_b,r.feature_b)) for r in pairs.itertuples()])
    sign=1 if g.y>=0 else -1
    for k in K:
        for corrected in (False,True):
            mask=np.zeros(g.n,dtype=bool);start=time.perf_counter();active=np.zeros(g.n)
            for _ in range(k):
                score=sign*(si-active);score[mask]=-np.inf;j=score.argmax();mask[j]=True
                if corrected:
                    np.add.at(active,ib[ia==j],pairs.interaction.to_numpy()[ia==j]);np.add.at(active,ia[ib==j],pairs.interaction.to_numpy()[ib==j])
            name='pair_corrected' if corrected else 'singleton_signed';out[f'{name}.{k}']=np.flatnonzero(mask).tolist()
            rows.append(dict(dataset=ds,query=q,method=name,k=k,worlds=g.n+len(pairs)*int(corrected),backwards=0,seconds=time.perf_counter()-start))
    write(folder/'selection.json',out);write(folder/'trace.json',audit);keys,keep,rm,vt,sep=verify(g,out)
    np.savez_compressed(folder/'native.npz',keep=keep,remove=rm,mask=np.array([np.isin(range(g.n),s) for s in keys]),y=g.y)
    for r in rows:
        i=keys.index(tuple(sorted(out[f"{r['method']}.{r['k']}"])));r.update(**metrics(g.y,keep[i],rm[i],floor(ds)))
    return rows
if __name__=='__main__':
    jobs=[r for r in read('locks/cohorts.json') if r['split']=='dev'];p.native.queries=p.wiki_index;p.assets();p.native.schedule();p.native.net_record(11)
    with ProcessPoolExecutor(max_workers=6) as pool:rows=sum(pool.map(one_extra,jobs),[])
    pd.DataFrame(rows).to_csv(OUT/'tables/supplement.csv',index=False)
