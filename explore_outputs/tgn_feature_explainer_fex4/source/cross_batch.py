"""Exact secondary two-batch feature intervention on prespecified development queries."""
import json, time
import numpy as np
import pandas as pd
import torch
from contexts import ROOT, m3, save
from harness import Calls, KS, calc, evaluate, rank

DEST=ROOT/'cross_batch'

def last_messages(batch):
    s,d,t,e=batch
    n=np.r_[s,d]
    recipients,rev=np.unique(n[::-1],return_index=True)
    pick=len(n)-1-rev
    return recipients,np.r_[d,s][pick],np.r_[t,t][pick],np.r_[e,e][pick]

class Commit:
    def __init__(self,net,before,last,after,batch,events,prev_nodes):
        n,p,t,e=last_messages(batch)
        keep=np.isin(e,events)|np.isin(n,prev_nodes)|np.isin(p,prev_nodes)
        n,p,t,e=(v[keep] for v in (n,p,t,e))
        self.net,self.n,self.p=net,n,p
        self.h=before[n];self.partner=before[p];self.raw=net.edge_raw_features[e]
        self.time=net.time_encoder((torch.as_tensor(t)-last[n])[:,None]).squeeze(1)
        self.post=after[n]
        self.prev_h=torch.tensor(n[:,None]==prev_nodes,dtype=torch.float64)
        self.prev_partner=torch.tensor(p[:,None]==prev_nodes,dtype=torch.float64)
        self.gather=torch.tensor(e[:,None]==events,dtype=torch.float64)
    def __call__(self,prev_change,raw_change):
        h=self.h+self.prev_h@prev_change
        p=self.partner+self.prev_partner@prev_change
        x=torch.cat([h,p,self.raw+self.gather@raw_change,self.time.expand_as(h)],dim=-1)
        out=self.net.memory_updater.memory_updater(x.flatten(0,1),h.flatten(0,1)).reshape_as(h)
        return out-self.post

class CrossBatch:
    def __init__(self,net,q,events,states,batches,finder):
        self.net=net;self.events=tuple(map(int,events));self.query=q['query']
        self.x=net.edge_raw_features[list(self.events)].reshape(-1).clone();self.ref=m3.event_reference(11).repeat(2)
        e=np.array(events);empty=np.empty(0,dtype=int)
        (m0,t0),(m1,t1),(m2,_)=states
        self.first=Commit(net,m0,t0,m1,batches[0],e,empty)
        self.second=Commit(net,m1,t1,m2,batches[1],e,self.first.n)
        carried=np.flatnonzero(~np.isin(self.first.n,self.second.n));self.carried=carried
        affected=np.r_[self.second.n,self.first.n[carried]]
        self.ctx=m3.Context(net,m2,q,finder);a=self.ctx.arrays
        self.rows={l:torch.tensor(a['nodes'+str(l)][:,None]==affected,dtype=torch.float64) for l in (0,1,2)}
        self.cols={l:torch.tensor(a['edges'+str(l)][:,:,None]==e,dtype=torch.float64) for l in (1,2)}
        self.slots=[sum(int(mat[:,:,i].sum()) for mat in self.cols.values()) for i in (0,1)]
        self.active={};self.fixed={}
        child=self.rows[0].bool().any(1);z=self.ctx.base[0]
        for l in (1,2):
            active=self.rows[l].bool().any(1)|self.cols[l].bool().any((1,2))|child.reshape(-1,10).any(1)
            self.active[l]=torch.flatnonzero(active) if hasattr(torch,'flatnonzero') else torch.nonzero(active).flatten()
            st,nt,ef,mask=self.ctx.static[l]
            z,_=net.embedding_module.aggregate(l,self.ctx.base[l],st,z.reshape(-1,10,172),nt,ef,mask)
            self.fixed[l]=z;child=active
    def __call__(self,x):
        b=len(x);raw=(x-self.x).reshape(b,2,172)
        first=self.first(raw[:,:0,:],raw);second=self.second(first,raw)
        post=torch.cat([second,first[:,self.carried]],dim=1)
        rows={i:self.ctx.base[i]+sel@post for i,sel in self.rows.items()}
        z=rows[0]
        for i in (1,2):
            ix=self.active[i]
            if len(ix)==0:
                z=self.fixed[i].expand(b,-1,-1);continue
            st,nt,ef,mask=self.ctx.static[i]
            def expand(v):
                y=v[ix]
                return y.expand(b,*y.shape).flatten(0,1)
            z_in=z.reshape(b,-1,10,172)[:,ix].reshape(-1,10,172)
            features=expand(ef)+(self.cols[i][ix].flatten(0,1)@raw).reshape(-1,10,172)
            z_act,_=self.net.embedding_module.aggregate(i,rows[i][:,ix].reshape(-1,172),expand(st),z_in,expand(nt),features,expand(mask))
            z=self.fixed[i].expand(b,-1,-1).index_copy(1,ix,z_act.reshape(b,len(ix),172))
        return self.net.affinity_score(z[:,0],z[:,1]).flatten()

def go():
    spec=json.loads((DEST/'protocol.json').read_text())
    cohort=pd.read_csv(ROOT/'cohort.csv').set_index('query');data=m3.Dataset()
    t_start=time.perf_counter()
    net,ck=m3.model(data,11,1985,'cpu');groups=data.train_batches+data.val_batches+data.batches(data.test)
    mem,old=m3.empty(net);previous=0
    finder=data.finder(pd.concat((data.train,data.val,data.test)));net.set_neighbor_finder(finder)
    checks=[];oracles={};selections={};timings=[]
    for qid,events in zip(spec['queries'],spec['donors']):
        q=cohort.loc[qid].to_dict();q['query']=qid;b=int(q['batch']);t=time.perf_counter()
        batches=groups[b-2:b]
        assert batches[0][3][np.flatnonzero(batches[0][0]==q['source'])[-1]]==events[0]
        assert batches[1][3][np.flatnonzero(batches[1][1]==q['destination'])[-1]]==events[1]
        with torch.no_grad():
            for batch in groups[previous:b-2]:mem,old=m3.replay_step(net,mem,old,batch)
            states=[(mem,old)]
            for batch in batches:
                mem,old=m3.replay_step(net,mem,old,batch);states.append((mem,old))
            previous=b
            fn=CrossBatch(net,q,events,states,batches,finder);elapsed=time.perf_counter()-t
            oracle=Calls(fn);x,ref=fn.x.numpy(),fn.ref.numpy();rng=np.random.default_rng(qid)
            probes=np.stack([x,ref,np.where(rng.random(344)<.25,ref,x),np.where(rng.random(344)<.5,x,ref)])
            expected=[];orig=net.edge_raw_features[events].clone()
            try:
                for raw in probes:
                    net.edge_raw_features[events]=torch.from_numpy(raw.reshape(2,172))
                    m,last=states[0]
                    for batch in batches:m,last=m3.replay_step(net,m,last,batch)
                    expected.append(m3.native(net,m,q))
            finally:net.edge_raw_features[events]=orig
            err=np.max(abs(oracle.val(probes)-expected))
        g=oracle.grad(x)[0]
        v=rng.normal(size=(3,344));v/=np.linalg.norm(v,axis=1,keepdims=True)
        fd=(oracle.val(x+1e-5*v)-oracle.val(x-1e-5*v))/2e-5
        fd_error=np.max(abs(fd-v@g));assert err<1e-8 and fd_error<1e-5
        checks.append(dict(query=qid,events=json.dumps(events),first_recipients=json.dumps(fn.first.n.tolist()),second_recipients=json.dumps(fn.second.n.tolist()),direct_slots=json.dumps(fn.slots),native_logit=expected[0],native_substitution_max_error=err,fd_max_error=fd_error,earlier_feature_gradient_norm=np.linalg.norm(g[:172]),later_feature_gradient_norm=np.linalg.norm(g[172:]),replay_capture_seconds=elapsed))
        pd.DataFrame(checks).to_csv(DEST/'qualification.csv',index=False)
        values,profile,_=calc(fn,oracle,x,ref,11,qid,'dev',new_method='agop_secant')
        assert set(values)==set(spec['methods'])
        folder=DEST/str(qid);folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/'scores.npz',x=x,ref=ref,**values)
        chosen={(m,k):rank(a)[:k].tolist() for m,a in values.items() for k in KS}
        save(folder/'selections.json',[dict(method=m,k=k,indices=ids,features=[[events[i//172],i%172] for i in ids]) for (m,k),ids in chosen.items()])
        save(folder/'lock.json',dict(sha256=m3.digest(folder/'selections.json'),scores=m3.digest(folder/'scores.npz')))
        oracles[qid]=fn;selections[qid]=chosen
        for m,(secs,f,rev,rr) in profile.items():timings.append(dict(query=qid,method=m,seconds=secs,forward_rows=f,reverse_calls=rev,reverse_rows=rr))
    rows=[]
    for qid,fn in oracles.items():
        folder=DEST/str(qid)
        assert json.loads((folder/'lock.json').read_text())['sha256']==m3.digest(folder/'selections.json')
        oracle=Calls(fn);x,ref=fn.x.numpy(),fn.ref.numpy()
        rows.extend(dict(query=qid,seed=11,method=m,k=k,**d) for m,k,d in evaluate(oracle,x,ref,selections[qid],oracle.val(x)[0]))
    pd.DataFrame(rows).to_csv(DEST/'fidelity.csv',index=False)
    pd.DataFrame(timings).to_csv(DEST/'cost.csv',index=False)
    assert ck['parameter_hash']==m3.parameter_hash(net)
    save(DEST/'completed.json',dict(seconds=time.perf_counter()-t_start,protocol_sha256=m3.digest(DEST/'protocol.json'),parameter_hash=ck['parameter_hash'],checkpoint=ck['sha256']))
if __name__=='__main__':go()
