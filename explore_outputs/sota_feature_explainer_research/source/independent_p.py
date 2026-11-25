"""Replay the frozen eight-address selection via mutable original memory for every target."""
from numerics_p import *
def run(seed):
    net,ck=native.net_record(seed);groups=native.schedule()[0];rows=[];ds=pd.read_csv(ROOT/'tables/donors.csv')
    mem,last=empty(net);pos=0
    with torch.no_grad():
        for q,row in registry().query("split=='test'").join(ds.groupby('query').batch.min().rename('first')).sort_values('first').iterrows():
            fn,cols=context(q,seed);game=Game(fn,cols)
            folder=ROOT/f'runs/test/{q}_{seed}';agg=pd.read_csv(folder/'revised.csv').query("method=='anchored' and k==8").iloc[0]
            sel=json.loads((folder/'revision_lock.json').read_text())['selections'][str(('anchored',8))]
            first=int(ds[ds['query']==q].batch.min());assert first>=pos
            for g in groups[pos:first]:mem,last=replay_step(net,mem,last,g)
            pos=first
            for keep in (True,False):
                x=game.points([sel],[0],keep)[0];y,s=full_logit(net,groups,(mem,last,first),int(row.batch),row,fn.events,torch.tensor(x),slow=True)
                error=abs(y-game.value(x[None])[0]);endpoint=abs(abs(game.y-y)-agg.meanref) if keep else abs(game.y-y-agg.removal)
                assert max(error,endpoint)<1e-8
                rows.append(dict(query=q,seed=seed,keep=keep,mutable=y,compact_error=error,table_error=endpoint,seconds=s))
    pd.DataFrame(rows).to_csv(ROOT/f'tables/selected_native_{seed}.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]))
