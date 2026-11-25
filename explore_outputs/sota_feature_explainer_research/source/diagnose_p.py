from p_core import *
from scipy.special import expit
from math import comb
from itertools import combinations
def references(fn,cols):
    fit=pd.read_csv(F1/'cohort.csv').query("split=='fit'")
    raw=fn.net.edge_raw_features
    # The empirical rows are legitimate historic vectors, repeated at both donor positions.
    base=fn.x.numpy()
    vals=[fn.ref.numpy()]+[np.tile(raw[int(fit.event.iloc[i])].numpy(),2) for i in (0,-1,len(fit)//2)]+[np.zeros_like(base)]
    return np.array([np.where(np.isin(np.arange(len(base)),cols),r,base) for r in vals])
def run(seed):
    rows=[];interaction=[];robust=[];path=[]
    for q in registry().query("split=='dev'").index:
        fn,cols=context(q,seed);cols=cols[np.r_[0:4,32:36]];x=fn.x.numpy();refs=references(fn,cols)
        bits=(np.arange(256)[:,None]>>np.arange(8)&1).astype(bool);inds=np.where(bits.sum(1)==4)[0];values=[];ranks=[]
        for j,r in enumerate(refs):
            o=s4.Oracle(fn,cols);inputs=np.tile(x,(256,1));inputs[:,cols]=np.where(bits,x[cols],r[cols]);tic=time.perf_counter()
            y=o.forward(inputs);values.append(y);eff=y[-1]-y
            single=eff[255^(1<<np.arange(8))];v=o.grad(x)[0][cols]*(x-r)[cols]
            from itertools import permutations
            # Enumerate two outer orders and four-player inner permutations via subset weights.
            ow=np.zeros(8)
            for i in range(8):
                mask=(15 if i<4 else 240);others=mask^(1<<i)
                for s in range(256):
                    if s&~others:continue
                    for off in [0,255^mask]:ow[i]+=(y[s|off|1<<i]-y[s|off])/(8*comb(3,s.bit_count()))
            assert abs(ow.sum()-(y[-1]-y[0]))<1e-8
            top=lambda v:int(sum(1<<i for i in np.argsort(-abs(v),kind='stable')[:4]))
            sels={'owen':top(ow),'singletons':top(single),'gradient':top(v),'exact_keep':int(inds[np.argmin(abs(eff[inds]))]),'exact_remove':int(inds[np.argmax(abs(eff[255^inds]))])}
            greedy=0
            for _ in range(4):
                choices=[greedy|(1<<i) for i in range(8) if not greedy&(1<<i)];greedy=choices[np.argmin(abs(eff[choices]))]
            sels['greedy_keep']=greedy;ranks.append(sels)
            for name,m in sels.items():rows.append(dict(query=q,seed=seed,ref=j,method=name,keep=abs(eff[m]),remove=eff[255^m],mask=m,empty=abs(eff[0]),seconds=time.perf_counter()-tic))
            for i,l in combinations(range(8),2):
                ab=(1<<i)|(1<<l);pool=np.array([s for s in range(256) if s&ab==0])
                dd=y[pool|ab]-y[pool|1<<i]-y[pool|1<<l]+y[pool];weights=np.array([1/(7*comb(6,int(s).bit_count())) for s in pool])
                rng=np.random.default_rng([q,i,l]);sample=rng.choice(dd,16,p=weights)
                interaction.append(dict(query=q,seed=seed,ref=j,scope='within' if i//4==l//4 else 'cross',i=i,l=l,observed=dd[-1],shapley=weights@dd,sampled=sample.mean()))
        y=np.array(values);err=abs(y[:,-1,None]-y);rob=err[:3].max(0)
        m=inds[np.argmin(rob[inds])]
        for n,s in ranks[0].items():robust.append(dict(query=q,seed=seed,name=n,worst3=rob[s],alternate=err[3,s],oracle3=rob[m],oracle_alt=err[3,m],mean_only=err[0,s],selected=s))
        # Independent raw path analysis: inject edge-row changes in GRU bank only or direct readout only.
        class Route(native.HistoricalRows):
            def _read(self,update,x,change):
                return super()._read((lambda ix:torch.zeros_like(update(ix))) if self.direct else update,x,change if self.direct else torch.zeros_like(change))
        rt=Route(seed,q,fn.events);v=x.copy();v[cols]=refs[0][cols]
        with torch.no_grad():
            for route in ('direct','memory'):
                rt.direct=route=='direct';path.append(dict(query=q,seed=seed,route=route,effect=fn.native-rt(torch.tensor(v[None]))[0].item(),full=fn.native-y[0,0]))
        np.savez_compressed(ROOT/f'traces/discovery_{q}_{seed}.npz',columns=cols,logits=y,refs=refs,events=fn.events)
    for a,data in [('discovery',rows),('interaction',interaction),('robust',robust),('path',path)]:pd.DataFrame(data).to_csv(ROOT/f'tables/{a}_{seed}.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]))
