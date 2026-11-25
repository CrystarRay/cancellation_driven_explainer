from data import *
def run():
    extra=[];timeline=[];ledger=pd.read_csv(ROOT/'tables/measurements.csv')
    for ds in ('wiki','reddit','uci'):
        df,x,n=load(ds);df=df.set_index('e_idx');cohort=json.loads((ROOT/f'configs/{ds}_cohort.json').read_text())
        for r in cohort:
            timeline.append(dict(dataset=ds,query=r['query'],split=r['split'],query_time=r['time'],events=[dict(event_id=e,timestamp=df.at[e,'ts'],age=r['time']-df.at[e,'ts'],sender=df.at[e,'u'],receiver=df.at[e,'i']) for e in r['events']]))
        for arch in ('TGN','TGAT'):
            t=ledger[(ledger.dataset==ds)&(ledger.model==arch)&ledger.method.isin(['gradient_search','P6'])].groupby(['query','method']).panel.mean().unstack()
            v=(t.P6-t.gradient_search).to_numpy();rng=np.random.default_rng(742);b=v[rng.integers(len(v),size=(50000,len(v)))].mean(1);lo,hi=np.quantile(b,[.00625,.99375])
            extra.append(dict(dataset=ds,model=arch,mean=v.mean(),lo9875=lo,hi9875=hi))
    dump(ROOT/'configs/event_provenance.json',timeline);pd.DataFrame(extra).to_csv(ROOT/'tables/primary_sensitivity.csv',index=False)
    # No new selection; show P6 performance across six successive four-window blocks.
    t=ledger[ledger.method=='P6'].copy();t['block']=t.window//4
    t.groupby(['dataset','model','block'])[['panel','unseen','suppression']].mean().reset_index().to_csv(ROOT/'tables/chronological_windows.csv',index=False)
if __name__=='__main__':run()
