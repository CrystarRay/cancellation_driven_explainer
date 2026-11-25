from owen_b import *
from itertools import combinations
def greedy(g,back,limit):
    start=time.perf_counter();before=g.counts();mask=np.ones(g.n,bool) if back else np.zeros(g.n,bool)
    outputs={};trace=[]
    while mask.sum()!=(min(K) if back else max(K)):
        choices=np.flatnonzero(mask if back else ~mask);idx=[];unique={}
        bases=g.points([np.flatnonzero(mask)],[0,1,2])
        # Equal-value interventions are identical native histories, including noop candidates.
        for j in choices:
            for ri in range(3):
                point=bases[ri].copy();col=g.cols[j];point[col]=g.refs[ri,col] if back else g.x[col]
                key=point.tobytes();idx.append(unique.setdefault(key,len(unique)))
        if (g.counts()-before)[0]+len(unique)>limit:break
        vals=[]
        keys=list(unique)
        for a in range(0,len(keys),48):vals.extend(g.value(np.stack([np.frombuffer(k,dtype=float) for k in keys[a:a+48]])))
        y=np.asarray(vals)[idx].reshape(-1,3);loss=abs(y-g.y).mean(1);i=loss.argmin();j=int(choices[i]);mask[j]=not back
        trace.append(dict(edit=j,loss=loss[i],keep=y[i],size=int(mask.sum()),worlds=int((g.counts()-before)[0])))
        if mask.sum() in K:outputs[int(mask.sum())]=(np.flatnonzero(mask),g.counts()-before,time.perf_counter()-start,list(trace))
    return outputs,dict(direction='backward' if back else 'forward',limit=limit,size=int(mask.sum()),worlds=int((g.counts()-before)[0]),seconds=time.perf_counter()-start)
class Run:
    def __init__(self,job,stage):
        self.r,self.sd,self.d,self.phase=job;r=self.r;self.ds=r['dataset'];self.q=r['query'];self.stage=stage
        self.folder=OUT/f'runs/{self.phase}/{self.ds}_{self.q}_{self.sd}_{self.d}/{stage}';self.folder.mkdir(parents=True,exist_ok=True)
        self.done=(self.folder/'metrics.csv').exists();self.selections={};self.scores={};self.trace={};self.records=[];self.aux=[]
        if not self.done:
            start=time.perf_counter();self.g=game(r,self.sd,self.d);self.setup=time.perf_counter()-start
    def record(self,name,k,sel,score,trace,count,sec,acq_s=0.,acq_worlds=0):
        tag=f'{name}.{k}';ss=list(map(int,sel));assert len(set(ss))==len(ss)==k and min(ss)>=0 and max(ss)<self.d
        self.selections[tag]=ss;self.scores[tag]=np.asarray(score);self.trace[tag]=trace
        self.records.append(dict(dataset=self.ds,query=self.q,seed=self.sd,d=self.d,k=k,method=name,tag=tag,phase=self.phase,worlds=int(count[0]),back=int(count[2]),grad_rows=int(count[3]),acq_worlds=int(acq_worlds),acq_s=acq_s,selection_s=sec,setup_s=self.setup))
    def rank(self,name,score,count,sec,wrap=False):
        for k in K:
            start=time.perf_counter();sel=p.top(abs(score),k);tk=time.perf_counter()-start
            self.record(name,k,sel,score,[],count,sec+tk,sec,count[0])
            if wrap:
                g=self.g;before=g.counts();t=time.perf_counter();ss,tr,_,signed=s.solve(g,k,s.BASE,initial=score)
                self.record('wrap_'+name,k,ss,signed,tr,count+g.counts()-before,sec+time.perf_counter()-t,sec,count[0])
    def core(self):
        g=self.g
        if self.phase=='main':
            root=P6/f'runs/test/{self.ds}_{self.q}_{self.sd}_{self.d}';z=pd.read_csv(root/'metrics.csv');sel=orig.get(root/'selections.json')
            with np.load(root/'credits.npz') as cr:
                for row in z[z.method.isin(['P6','P2','P4','ordinary','IG3_exchange','gradient','ig'])].itertuples():
                    self.record(row.method,row.k,sel[row.tag],cr[row.tag],dict(origin=str(root/'trace.json'),tag=row.tag),[row.worlds,0,row.back,row.grad_rows],row.selection_s,row.selection_s if row.method in ['ig','gradient'] else 0,row.worlds if row.method in ['ig','gradient'] else 0)
        else:
            for k in K:
                for m in ['P6','P2','ordinary']:
                    st=time.perf_counter();co=g.counts()
                    ss,tr,_,sv=solve(g,k,Policy(**orig.get('locks/final.json')['policy'])) if m=='P6' else acquire(g,k,m)
                    self.record(m,k,ss,sv,tr,g.counts()-co,time.perf_counter()-st)
        for m in (['gradient','ig','midpoint'] if self.phase=='main' else ['ig']):
            before=g.counts();st=time.perf_counter();a=b.credit(g,m);cnt=g.counts()-before;t=time.perf_counter()-st
            if self.phase=='main' and m in ['gradient','ig']:
                # Reuse archived rankings, charge freshly acquired credits to each wrapped selection.
                assert np.allclose(self.scores[m+'.4'],a,atol=1e-6)
                for k in K:
                    tick=g.counts();ts=time.perf_counter();ss,tr,_,credit=s.solve(g,k,s.BASE,initial=a)
                    self.record('wrap_'+m,k,ss,credit,tr,cnt+g.counts()-tick,t+time.perf_counter()-ts,t,cnt[0])
            else:self.rank(m,a,cnt,t,True)
        if self.phase!='main':return
        h=pd.read_csv(P6/f'census/{self.ds}_{self.q}.csv.gz',usecols=['event','timestamp','appearances','paths'],dtype={'paths':str}).set_index('event')
        events=np.asarray(g.events)[g.cols//172];rng=np.random.default_rng([73018,self.q,self.d]);tie=rng.permutation(self.d)
        orders={'random_top':tie,'recency':tie[np.argsort(-h.loc[events[tie]].timestamp.to_numpy(),kind='stable')],'structural':sorted(tie,key=lambda i:-int(h.loc[events[i],'paths']))}
        for k in K:
            for m,order in orders.items():self.record(m,k,order[:k],[],[],[0,0,0,0],0.)
            start=time.perf_counter();co=g.counts();signed=g.grad(g.x[None])[0,g.cols]*g.dx[:3,g.cols];ss=p.descend(p.top(abs(signed[0]),k),signed,signed.sum(1))
            self.record('signed_balance',k,ss,signed[0],[],g.counts()-co,time.perf_counter()-start)
            start=time.perf_counter();co=g.counts();ss,tr,info,credit=b.prior(g,k,'mask');self.record('mask',k,ss,credit,dict(steps=tr,info=info),g.counts()-co,time.perf_counter()-start)
    def medium(self):
        g=self.g
        for m in ['ablation','kernel']:
            st=time.perf_counter();co=g.counts();v=b.credit(g,m);self.rank(m,v,g.counts()-co,time.perf_counter()-st,m=='ablation')
    def owen(self):
        g=self.g;v,cnt,sec,info=author(g);self.aux.append(dict(method='author8',seconds=sec,**info))
        if v is not None:self.rank('author8',v,cnt,sec,True)
    def high(self):
        g=self.g;v,cnt,sec,info=author(g,550,96,32768);self.aux.append(dict(method='author550',seconds=sec,**info))
        if v is not None:self.rank('author550',v,cnt,sec,True)
    def paths(self):
        g=self.g;rr=[permutation(g,ri,4 if ri==0 else 2) for ri in range(3)]
        np.savez_compressed(self.folder/'paths.npz',**{str(i):np.array([v[0] for v in xx]) for i,xx in enumerate(rr)})
        for n in [1,2,4]:
            score=np.mean([v[0] for v in rr[0][:n]],0);_,cnt,t=rr[0][n-1];self.rank('perm'+str(n),score,cnt,t,True)
        slopes=np.zeros((25,g.n));cnt=sum(xx[1][1] for xx in rr);sec=sum(xx[1][2] for xx in rr)
        for ri,xx in enumerate(rr):slopes[ri]=np.mean([v[0] for v in xx[:2]],0)
        for k in K:
            st=time.perf_counter();before=g.counts();ss,tr,_,sv=s.solve(g,k,s.BASE,slopes=slopes)
            self.record('perm_guided',k,ss,sv,tr,cnt+g.counts()-before,sec+time.perf_counter()-st,sec,cnt[0])
    def greedy(self):
        for back,cap in [(True,2048),(False,65536)]:
            answer,meta=greedy(self.g,back,cap);self.aux.append(meta)
            for k,(ss,cnt,sec,tr) in answer.items():self.record(meta['direction'],k,ss,[],tr,cnt,sec)
    def finish(self):
        g=self.g;f=self.folder
        save(f/'attempts.json',self.aux);save(f/'selections.json',self.selections);save(f/'traces.json',self.trace)
        np.savez_compressed(f/'scores.npz',**self.scores)
        if self.records:
            masks=list(dict.fromkeys(tuple(sorted(v)) for v in self.selections.values()));idx={v:i for i,v in enumerate(masks)}
            keep,remove,t=orig.native_verify(g,masks)
            origfolder=P6/f'runs/test/{self.ds}_{self.q}_{self.sd}_{self.d}'
            for row in self.records:
                i=idx[tuple(sorted(self.selections[row['tag']]))];row.update(index=i,verify_s=t/len(masks),verify_worlds=22,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**c.stats(g.y,keep[i],remove[i]))
            if self.stage=='core' and self.phase=='main':
                hist=pd.read_csv(origfolder/'metrics.csv').set_index('tag')
                a=np.load(origfolder/'native.npz');tol=2e-8 if self.sd else 2e-5
                assert np.array_equal(a['cols'],g.cols) and np.array_equal(a['events'],g.events)
                for row in self.records:
                    if row['tag'] in hist.index:
                        j=int(hist.loc[row['tag'],'index']);assert max(abs(keep[row['index']]-a['keep'][j]).max(),abs(remove[row['index']]-a['remove'][j]).max())<tol
            np.savez_compressed(f/'native.npz',keep=keep,remove=remove,events=g.events,cols=g.cols,x=g.x,refs=g.refs,ids=g.ids,y=g.y)
        pd.DataFrame(self.records,columns=None if self.records else ['method','k','worlds']).to_csv(f/'metrics.csv',index=False)
def task(arg):
    job,stage=arg;runner=Run(job,stage)
    if not runner.done:getattr(runner,stage)();runner.finish()
def launch(stages,ph='main'):
    init();assert (OUT/'tables/exact.csv').exists()
    for seed in [11,29,47]:p.native.net_record(seed)
    js=jobs(ph);limits={ds:[r['query'] for r in rows(ph) if r['dataset']==ds][:4] for ds in DS}
    tasks=[(j,m) for m in stages for j in js if m!='high' or j[1] in [0,11] and j[0]['query'] in limits[j[0]['dataset']]]
    with ProcessPoolExecutor(int(os.getenv('B_WORKERS',32))) as ex:list(ex.map(task,tasks,chunksize=1))
if __name__=='__main__':launch(sys.argv[1].split(','),sys.argv[2] if len(sys.argv)>2 else 'main')
