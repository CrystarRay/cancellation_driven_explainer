"""Native raw-event feature interventions with a shared compact two-event replay cache."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
sys.path.insert(0,str(EXP/'gate_conditioned_geometry_r0'/'source'))
from extract import Dataset, Context, model, logits, replay_step, empty, parameter_hash, excluded
FEX1=EXP/'historical_feature_explainer_fex1'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def cohort():
    pairs,ids=excluded()
    used_batches=set()
    tables=[EXP/'gate_conditioned_geometry_r0'/d/'observations.csv' for d in ('seed11','pilot')]
    tables += [EXP/'tgn_feature_explainer_fex0/cohort.csv',FEX1/'cohort.csv',EXP/'tgn_feature_discovery_fex2/cohort.csv']
    for path in tables:
        tab=pd.read_csv(path)
        pairs.update(zip(tab.source,tab.destination))
        used_batches.update(tab.batch.astype(int))
        for col in ('query','edge','source_message','destination_message','update_edge','event','raw_event'):
            if col in tab:ids.update(tab[col])
    d=Dataset()
    groups=d.train_batches+d.val_batches+d.batches(d.test)
    last_fit=pd.read_csv(FEX1/'cohort.csv').query('split=="fit"').batch.max()
    test_start=len(d.train_batches)+len(d.val_batches)
    result=[]
    for split,span,n in [('dev',range(last_fit+2,test_start),8),('test',range(test_start+1,len(groups)),12)]:
        for b,chunk in enumerate(np.array_split(span,n)):
            mid=np.roll(chunk,-(len(chunk)//2))
            order=sorted(mid,key=lambda z:z in used_batches)
            for i in order:
                src,dst,t,e=groups[i-1]
                si=dict(zip(src,range(len(e))));di=dict(zip(dst,range(len(e))))
                for u,v,ts,q in zip(*groups[i]):
                    if (u,v) in pairs or u not in si or v not in di or ts<=max(t):continue
                    j,h=si[u],di[v]
                    event1,event2=e[j],e[h]
                    if event1==event2 or {q,event1,event2}&ids:continue
                    result.append(dict(split=split,block=b,batch=i,source=u,destination=v,time=ts,query=q,source_message=event1,destination_message=event2,source_event_time=t[j],destination_event_time=t[h],source_event_partner=dst[j],destination_event_partner=src[h],previously_sampled_batch=i in used_batches))
                    pairs.add((u,v));ids.update([q,event1,event2]);break
                else:continue
                break
            else:raise ValueError(('no qualifying target',split,b))
    path=ROOT/'cohort.csv'
    pd.DataFrame(result).to_csv(path,index=False)
    (ROOT/'cohort_lock.json').write_text(json.dumps(dict(sha256=digest(path),rules='Eight consecutive validation blocks after FEX1 fit and twelve test blocks; middle-first within each block; prefer unused native batches; first positive link with two distinct available recipient last messages and unused target pair, target ID and donor event IDs.',prior_tables={str(p):digest(p) for p in tables}),indent=2)+'\n')

@lru_cache(maxsize=1)
def inference_model(seed):
    # Use precisely the same native modules/weights. The data tables are shared across levels.
    d=Dataset()
    return model(d,seed,1985,'cpu')[0]

def event_reference(seed):
    with np.load(FEX1/f'seed{seed}/geometry.npz') as z:
        return torch.from_numpy(z['reference'].copy())

class EventFeatures:
    def __init__(self,net,arrays,seed,level):
        if level not in (1,2):raise ValueError(level)
        self.net=net;self.level=level
        self.events=tuple(int(i) for i in arrays['events'][:level])
        self.x=net.edge_raw_features[list(self.events)].clone().reshape(-1)
        self.ref=event_reference(seed).repeat(level)
        self.query=int(arrays['query'])
        q={key:arrays[key].item() for key in ('source','destination','time')}
        ctx=Context(net,None,q,None,arrays=arrays)
        self._base=ctx.base
        self._stat=ctx.static
        active=np.flatnonzero(arrays['recipient_event_index']<level)
        self._h=torch.tensor(arrays['recip_pre'][active])
        self._prev_partner=torch.tensor(arrays['partner_pre'][active])
        self._time=torch.tensor(arrays['recipient_te'][active])
        self._post=torch.tensor(arrays['recip_post'][active])
        self._owner=torch.tensor(arrays['recipient_event_index'][active])
        self.recipients=arrays['recipient'][active].tolist()
        self._node_mask={l:torch.tensor(arrays[f'nodes{l}'][:,None]==np.asarray(self.recipients),dtype=torch.float64) for l in (0,1,2)}
        self._event_mask={l:torch.tensor(arrays[f'edges{l}'][:,:,None]==np.array(self.events),dtype=torch.float64) for l in (1,2)}
        self.slots=[sum(int(self._event_mask[l][:,:,j].sum()) for l in (1,2)) for j in range(level)]
        # Branches with no possible varying feature/memory can be cached exactly.
        self._active={};self._original={}
        child=self._node_mask[0].bool().any(1)
        z=self._base[0]
        with torch.no_grad():
            for l in (1,2):
                here=self._node_mask[l].bool().any(1) | self._event_mask[l].bool().any((1,2)) | child.reshape(-1,10).any(1)
                self._active[l]=torch.nonzero(here).flatten()
                st,nt,ef,mask=self._stat[l]
                z,_=net.embedding_module.aggregate(l,self._base[l],st,z.reshape(-1,10,172),nt,ef,mask)
                self._original[l]=z.detach()
                child=here

    def __call__(self,x,memory=True,readout=True):
        if x.ndim!=2 or x.shape[1]!=172*self.level or x.dtype!=torch.float64:raise ValueError('Expected float64 [B,172*level]')
        b=len(x)
        raw=x.reshape(b,self.level,172)
        original=self.x.reshape(1,self.level,172)
        hid=self._h.expand(b,-1,-1)
        memory_input=raw if memory else original.expand_as(raw)
        msg=torch.cat([hid,self._prev_partner.expand_as(hid),memory_input[:,self._owner,:],self._time.expand_as(hid)],2)
        post=self.net.memory_updater.memory_updater(msg.reshape(-1,688),hid.reshape(-1,172)).reshape_as(hid)
        features={l:self._base[l]+self._node_mask[l]@(post-self._post) for l in (0,1,2)}
        z=features[0]
        for l in (1,2):
            ix=self._active[l]
            st,nt,ef,mask=self._stat[l]
            def expanded(v):
                v=v.index_select(0,ix)
                return v.expand((b,)+v.shape).reshape(b*len(ix),*v.shape[1:])
            if not len(ix):
                z=self._original[l].expand(b,-1,-1)
                continue
            ef_var=expanded(ef)
            if readout:
                delta=self._event_mask[l][ix].flatten(0,1)@(raw-original)
                ef_var=ef_var+delta.reshape(b*len(ix),10,172)
            out,_=self.net.embedding_module.aggregate(l,features[l][:,ix,:].reshape(-1,172),expanded(st),
                z.reshape(b,-1,10,172)[:,ix,:,:].reshape(-1,10,172),expanded(nt),ef_var,expanded(mask))
            z=self._original[l].expand(b,-1,-1).index_copy(1,ix,out.reshape(b,len(ix),172))
        return self.net.affinity_score(z[:,0],z[:,1]).ravel()

def load_context(seed,query,level):
    path=ROOT/'contexts'/f'seed{seed}'/f'q{query}.npz'
    with np.load(path) as f:arrays={key:f[key] for key in f.files}
    return EventFeatures(inference_model(int(seed)),arrays,int(seed),int(level))

def native(net,memory,q):
    return logits(net,memory,*[np.array([q[k]]) for k in ('source','destination','time')]).item()

@torch.no_grad()
def capture_arrays(net,mem,before,old,batch,q,finder,donors):
    """Capture all variable GRU operands and their exact recursive readout."""
    s,v,t,e=batch
    ctx=Context(net,mem,q,finder)
    recipients=[];partners=[];positions=[];which=[]
    for j,donor in enumerate(donors):
        p=np.flatnonzero(e==donor).item()
        for seq,other in ((s,v),(v,s)):
            u=seq[p]
            if p==np.flatnonzero(seq==u)[-1]:
                recipients.append(u);partners.append(other[p]);positions.append(p);which.append(j)
    assert len(recipients)==len(set(recipients))
    encoding=net.time_encoder((torch.as_tensor(t[positions])-old[recipients])[:,None]).squeeze(1)
    arrays={**ctx.arrays,**{k:np.asarray(q[k]) for k in ('query','source','destination','time')},
            'events':donors,'recipient':np.array(recipients),'recipient_event_index':np.array(which),
            'recip_pre':before[recipients].numpy(),'partner_pre':before[partners].numpy(),'recipient_te':encoding.numpy(),'recip_post':mem[recipients].numpy()}
    return arrays

def extract(seed,split):
    path=ROOT/'cohort.csv'
    assert digest(path)==json.loads((ROOT/'cohort_lock.json').read_text())['sha256']
    if split=='test' and not (ROOT/'candidate_lock.json').exists():raise RuntimeError('Held-out release requires candidate_lock.json')
    roster=pd.read_csv(path);roster=roster[roster.split==split]
    folder=ROOT/'contexts'/f'seed{seed}';folder.mkdir(exist_ok=True,parents=True)
    d=Dataset();net,ck=model(d,seed,1985,'cpu')
    assert net.edge_raw_features.data_ptr()==net.embedding_module.edge_features.data_ptr()
    whash=parameter_hash(net);start=time.perf_counter()
    finder=d.finder(pd.concat([d.train,d.val,d.test]));net.set_neighbor_finder(finder)
    groups=d.train_batches+d.val_batches+d.batches(d.test)
    resume=folder/'dev_state.pt'
    if split=='dev':mem,last=empty(net);prev=0
    else:
        state=torch.load(resume,map_location='cpu',weights_only=True)
        assert state['checkpoint']==ck['sha256'] and state['cohort']==digest(path)
        mem,last,prev=state['mem'],state['last'],state['batch']
    checks=[]
    for q in roster.to_dict('records'):
        i=q['batch'];batch=groups[i-1];s,v,t,e=batch
        with torch.no_grad():
            for group in groups[prev:i-1]:mem,last=replay_step(net,mem,last,group)
            before,old=mem,last;mem,last=replay_step(net,mem,last,batch);prev=i
            donors=np.array([q['source_message'],q['destination_message']])
            arrays=capture_arrays(net,mem,before,old,batch,q,finder,donors)
            original=native(net,mem,q)
        for level in (1,2):
            fn=EventFeatures(net,arrays,seed,level)
            x=fn.x.clone().requires_grad_()
            f=fn(x[None]);g=torch.autograd.grad(f,x)[0]
            mask_error=abs(float(f.detach())-original)
            grads=[]
            for memory,readout in [(True,False),(False,True)]:
                y=fn(x[None],memory=memory,readout=readout)
                grads.append(torch.autograd.grad(y,x)[0])
            add=float((g-sum(grads)).abs().max())
            direction=np.random.default_rng([324987,q['query'],level]).normal(size=len(x))
            direction=torch.as_tensor(direction/np.linalg.norm(direction))
            fd_eps=1e-5
            with torch.no_grad():
                yy=fn(torch.stack([x+fd_eps*direction,x-fd_eps*direction,fn.ref]))
                fd_error=abs(float((yy[0]-yy[1])/(2*fd_eps)-g@direction))
                keep=net.edge_raw_features[list(fn.events)].clone()
                try:
                    net.edge_raw_features[list(fn.events)]=fn.ref.reshape(level,172)
                    cf,_=replay_step(net,before,old,batch)
                    forward_ref=native(net,cf,q)
                finally:net.edge_raw_features[list(fn.events)]=keep
                ref_error=abs(yy[-1].item()-forward_ref)
            row=dict(seed=seed,split=split,query=q['query'],level=level,logit=original,forward_error=mask_error,reference_error=ref_error,fd_error=fd_error,gradient_add_error=add,recipients=json.dumps([int(n) for n in fn.recipients]),direct_slots=json.dumps(fn.slots),tree_active1=len(fn._active[1]),tree_active2=len(fn._active[2]),memory_gradient_norm=grads[0].norm().item(),direct_gradient_norm=grads[1].norm().item())
            checks.append(row)
            pd.DataFrame(checks).to_csv(folder/f'{split}_checks.csv',index=False)
            if max(mask_error,ref_error)>1e-8 or fd_error>1e-5 or add>1e-9:raise ValueError(row)
        np.savez_compressed(folder/f"q{q['query']}.npz",**arrays)
    if split=='dev':
        torch.save(dict(mem=mem,last=last,batch=prev,checkpoint=ck['sha256'],cohort=digest(path)),resume)
    assert parameter_hash(net)==whash
    (folder/f'{split}_qualification.json').write_text(json.dumps(dict(seed=seed,split=split,count=len(checks),qualified=True,checkpoint=ck['sha256'],weight_hash=whash,cohort=digest(path),seconds=time.perf_counter()-start,checks_hash=digest(folder/f'{split}_checks.csv')),indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['cohort','dev','test'])
    parser.add_argument('seed',type=int,nargs='?')
    args=parser.parse_args()
    if args.phase=='cohort':cohort()
    else:extract(args.seed,args.phase)
