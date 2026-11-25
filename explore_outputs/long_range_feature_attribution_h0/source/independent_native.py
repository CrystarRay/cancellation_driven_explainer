"""Stateful native full-batch replay checks and curvature localization."""
import os,json,time,sys
import numpy as np,pandas as pd,torch
from independent_path import ROOT,OUT,EXP,Dataset,empty,replay_step,logits,model,parameter_hash,retrieval,active_masks
from native_h0 import load_context
def numeric(fn,x,**kwargs):
    a=torch.as_tensor(x,dtype=torch.float64).reshape(-1,172*len(fn.events))
    with torch.no_grad():return torch.cat([fn(z,**kwargs).reshape(-1) for z in a.split(16)]).detach().numpy()
def deriv(fn,x,**kwargs):
    z=torch.tensor(x,dtype=torch.float64,requires_grad=True)
    y=fn(z.reshape(1,-1),**kwargs)
    if not y.requires_grad:return np.zeros(z.numel())
    v=torch.autograd.grad(y.sum(),z,allow_unused=True)[0]
    return np.zeros(z.numel()) if v is None else v.detach().numpy().ravel()
@torch.no_grad()
def commit(net,batch):
    s,d,t,e=batch
    a,ms=net.get_raw_messages(s,None,d,None,t,e)
    b,md=net.get_raw_messages(d,None,s,None,t,e)
    assert not set(ms)&set(md)
    ms.update(md);net.update_memory(np.r_[a,b],ms)
def score(net,mem,q):
    return float(logits(net,mem,np.array([q['source']]),np.array([q['destination']]),np.array([q['time']])).detach()[0])
@torch.no_grad()
def native_forward(net,groups,before,last,q,raw,masks):
    event=int(q['event']);start=q['event_batch'];idx=q['batch']
    row=net.edge_raw_features[event].clone();assert net.edge_raw_features.data_ptr()==net.embedding_module.edge_features.data_ptr()
    net.memory.memory.copy_(before);net.memory.last_update.copy_(last)
    try:
        net.edge_raw_features[event]=torch.as_tensor(raw)
        states={}
        for j in range(start,idx):
            commit(net,groups[j])
            states[j]=net.memory.memory[masks[j]].detach().numpy().copy()
        return score(net,net.memory.memory,q),net.memory.memory.clone(),states
    finally:net.edge_raw_features[event]=row
def run(split,seed):
    t0=time.perf_counter()
    tab=pd.read_csv(ROOT/'cohort.csv').query('split==@split').sort_values('batch')
    if split=='test':
        if not list((ROOT/'locks').glob('*release*')) and not list((ROOT/'locks').glob('*confirm*')):raise RuntimeError('Wait for final release')
    qa=tab['query'].unique()
    tab=tab[(tab['query']==qa[0])|((tab['query']==qa[-1])&(tab.category.isin(['direct','long']))&(split=='test'))]
    data=Dataset();groups=data.train_batches+data.val_batches+data.batches(data.test);nf=data.finder(pd.concat([data.train,data.val,data.test]))
    net,ck=model(data,seed,1985,'cpu');net.set_neighbor_finder(nf)
    memory,last=empty(net);prev=0
    resume=EXP/f'autonomous_tgn_feature_explainer_fex3/contexts/seed{seed}/dev_state.pt'
    if resume.exists():
        st=torch.load(resume,map_location='cpu',weights_only=True)
        if st['batch']<=tab.event_batch.min():
            assert st['checkpoint']==ck['sha256']
            memory,last,prev=st['mem'],st['last'],int(st['batch'])
    rows=[];traj=[]
    for q in tab.sort_values('event_batch').to_dict('records'):
        a=q['event_batch'];ev=q['event']
        with torch.no_grad():
            for group in groups[prev:a]:memory,last=replay_step(net,memory,last,group)
        prev=a
        fn=load_context(seed,int(q['query']),(ev,))
        x=fn.x.detach().numpy().ravel();r=fn.ref.detach().numpy().ravel()
        assert np.array_equal(x,net.edge_raw_features[ev].numpy())
        mid=(x+r)/2
        exact_grad=deriv(fn,x)
        gmem=deriv(fn,x,readout=False)
        gread=deriv(fn,x,memory=False)
        rng=np.random.default_rng([740524,ev]);u=rng.normal(size=x.size);u/=np.linalg.norm(u)
        h=1e-5;xs=[x,r,mid,x+h*u,x-h*u]
        masks=active_masks(groups,retrieval(nf,q)[0],q)
        full=[native_forward(net,groups,memory,last,q,row,masks) for row in xs]
        vals=np.array([v[0] for v in full]);comp=numeric(fn,xs)
        observed,ref,midpoint=vals[:3]
        # The terminal midpoint hybrid uses the factual readout/direct feature midpoint.
        with torch.no_grad():
            net.edge_raw_features[ev]=torch.tensor(mid)
            try:hybrid=score(net,(full[0][1]+full[1][1])/2,q)
            finally:net.edge_raw_features[ev]=torch.as_tensor(x.copy())
        yrestored=native_forward(net,groups,memory,last,q,x,masks)[0]
        chord=(observed+ref)/2
        meta={k:q[k] for k in ['query','event','category','min_depth','max_depth']};meta.update(seed=seed,split=split)
        for j,ids in masks.items():
            s0,s1,sm=[v[2][j] for v in full[:3]]
            shift=np.linalg.norm(s0-s1);bend=np.linalg.norm(sm-(s0+s1)/2)
            traj.append(dict(**meta,batch=j,relative_batch=j-a,num_updated_ancestors=len(ids),state_displacement_norm=shift,midpoint_chord_distance=bend,chord_fraction=bend/shift if shift>1e-12 else np.nan))
        log_error=max(abs(vals-comp));fd_error=abs((vals[3]-vals[4])/(2*h)-exact_grad@u)
        add_error=np.max(abs(gmem+gread-exact_grad));restore_error=abs(yrestored-observed)
        rows.append(dict(**meta,native_original=observed,reference_logit=ref,midpoint_logit=midpoint,linear_memory_midpoint_logit=hybrid,full_row_logit_chord=midpoint-chord,memory_curvature_logit=midpoint-hybrid,downstream_chord_logit=hybrid-chord,memory_grad_norm=np.linalg.norm(gmem),direct_grad_norm=np.linalg.norm(gread),max_compact_error=log_error,native_fd_error=fd_error,path_derivative_sum_error=add_error,restore_error=restore_error,pass_all=log_error<1e-8 and fd_error<2e-5 and add_error<1e-8 and restore_error<1e-8))
        pd.DataFrame(rows).to_csv(OUT/f'native_{split}_{seed}.csv',index=False)
        assert rows[-1]['pass_all'],rows[-1]
    assert parameter_hash(net)==ck['parameter_hash']
    pd.DataFrame(traj).to_csv(OUT/f'curvature_{split}_{seed}.csv',index=False)
    (OUT/f'native_{split}_{seed}.json').write_text(json.dumps(dict(checkpoint=ck['sha256'],parameter_hash=ck['parameter_hash'],cases=len(rows),native_replays=6*len(rows),seconds=time.perf_counter()-t0),indent=2)+'\n')
if __name__=='__main__':torch.set_num_threads(1);run(sys.argv[1],int(sys.argv[2]))
