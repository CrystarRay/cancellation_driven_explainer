from pathlib import Path
import sys,json,argparse,time
import numpy as np,pandas as pd,torch
R=Path(__file__).resolve().parents[1]; E=R.parent
sys.path.insert(0,str(E/'temporal_sensitivity_sota_v1'))
from common_k import Dataset,model,empty,replay_step,logits,Context,parameter_hash

def excluded():
    pairs=set(); ids=set()
    for item in json.loads((E/'gradient_selection_v1/EXCLUSION_SOURCES.json').read_text())+[{'path':str(E/'agop_weight_geometry_r0/COHORT.csv')},{'path':str(E/'gradient_selection_v1/cohort.csv')}]:
        p=Path(item['path']);d=pd.read_csv(p)
        if 'dataset' in d:d=d[d.dataset=='wikipedia']
        pairs.update(zip(d.source,d.destination))
        for c in ['edge','event_id','anchor_edge','event']:
            if c in d:ids.update(d[c].dropna())
    return pairs,ids

def roster(data,pilot):
    train=data.train_batches;val=data.val_batches;test=data.batches(data.test)
    groups=train+val+test; pairs,ids=excluded();rows=[];skips=[]
    ranges=[(0,30,6),(31,60,6),(61,90,6)] if pilot else [(0,79,72),(80,len(val)-1,32),(len(val),len(val)+len(test)-1,64)]
    for split,(a,b,n) in zip(['fit','dev','test'],ranges):
        for offset in np.linspace(a,b,n).astype(int):
            k=len(train)+offset;src,dst,ts,edges=groups[k];prev=groups[k-1];ps=set(prev[0]);pdst=set(prev[1])
            for u,v,t,e in zip(src,dst,ts,edges):
                if u in ps and v in pdst and t>max(prev[2]) and (u,v) not in pairs and e not in ids:
                    rows.append(dict(batch=k,source=u,destination=v,time=t,edge=e,split=split));pairs.add((u,v));break
            else:skips.append(k)
    return groups,pd.DataFrame(rows),skips

def update(cell,h,x,offset=0.,fixed=False):
    ih=cell.weight_ih;hh=cell.weight_hh
    i,j,n=(ih@x+cell.bias_ih).chunk(3);a,b,c=(hh@h+cell.bias_hh).chunk(3)
    r=(i+a).sigmoid();z=(j+b+offset).sigmoid();cand=(n+r*c).tanh()
    ir,iz,inn=(torch.zeros_like(ih[:,:172]) if fixed else ih[:,:172]).chunk(3)
    hr,hz,hn=hh.chunk(3)
    dr=(r*(1-r))[:,None]*(ir+hr);dz=(z*(1-z))[:,None]*(iz+hz)
    dn=(1-cand**2)[:,None]*(inn+r[:,None]*hn+c[:,None]*dr)
    J=torch.diag(z)+(h-cand)[:,None]*dz+(1-z)[:,None]*dn
    return z*h+(1-z)*cand,J,z,r

def collect(seed,pilot):
    start=time.monotonic();dest=R/('pilot' if pilot else f'seed{seed}');dest.mkdir(exist_ok=True)
    data=Dataset();groups,tab,skips=roster(data,pilot);tab.to_csv(dest/'cohort.csv',index=False)
    m,ck=model(data,seed,1985,'cpu');old=parameter_hash(m);cell=m.memory_updater.memory_updater
    assert isinstance(cell,torch.nn.GRUCell) and cell.weight_ih.shape==(516,688)
    finder=data.finder(pd.concat([data.train,data.val,data.test]));m.set_neighbor_finder(finder)
    memory,last=empty(m);counts=np.zeros(len(memory));degree={};rows=[];arrays={}
    by={v['batch']:v for v in tab.to_dict('records')}
    def put(key,value):arrays.setdefault(key,[]).append(np.asarray(value))
    for ix,batch in enumerate(groups[:int(tab.batch.max())]):
        s,d,t,e=batch;pre=memory;prev=last
        with torch.no_grad():memory,last=replay_step(m,memory,last,batch)
        nodes=np.r_[s,d];counts[np.unique(nodes)]+=1
        for u,v in zip(s,d):degree.setdefault(u,set()).add(v);degree.setdefault(v,set()).add(u)
        q=by.get(ix+1)
        if q is None:continue
        distinct,rev=np.unique(nodes[::-1],return_index=True)
        picks=len(nodes)-1-rev
        native_time=m.time_encoder((torch.as_tensor(np.r_[t,t][picks])-prev[distinct])[:,None]).squeeze(1)
        ctx=Context(m,memory,q,finder);f,g=ctx.value_gradient()
        with torch.no_grad():native=float(logits(m,memory,np.array([q['source']]),np.array([q['destination']]),np.array([q['time']]))[0])
        for role in ['source','destination']:
            node=q[role];sel=np.flatnonzero((s if role=='source' else d)==node)[-1];partner=(d if role=='source' else s)[sel];gap=t[sel]-float(prev[node])
            h=pre[node];x=torch.cat([h,pre[partner],m.edge_raw_features[e[sel]],native_time[np.searchsorted(distinct,node)]])
            post,J,z,r=update(cell,h,x);jf=update(cell,h,x,fixed=True)[1]; rng=np.random.default_rng(int(q['edge'])*2+(role=='source'))
            V=rng.normal(size=(6,172));V/=np.linalg.norm(V,axis=1,keepdims=True);v=torch.tensor(V[0]);eps=1e-5
            def orig(delta):return cell(torch.cat([h+delta,x[172:]]),h+delta)
            fd=(orig(eps*v)-orig(-eps*v))/(2*eps)
            U=np.zeros((6,344));sl=slice(0,172) if role=='source' else slice(172,344);U[:,sl]=V
            with torch.no_grad():resp=ctx.responses(U,doses=(.001,)).reshape(6,2);signed=(resp[:,0]-resp[:,1])/.002
            gg=g[sl]; fd_error=float(max(abs(signed-V@gg)))
            # Very small centered derivative to qualify local gradient independently of primary-dose kinks.
            with torch.no_grad():ff=ctx.responses(U[:1],doses=(1e-6,)).ravel()
            check=abs((ff[0]-ff[1])/2e-6-V[0]@gg)
            assert abs(native-f)<1e-8 and (post-memory[node]).abs().max()<1e-11 and (fd-J@v).abs().max()<1e-8 and check<1e-5, (q,role,native-f,float((post-memory[node]).abs().max()),float((fd-J@v).abs().max()),check,signed[0],V[0]@gg)
            plus=update(cell,h,x,1)[1];minus=update(cell,h,x,-1)[1]
            rows.append(dict(**q,role=role,node=node,partner=partner,update_edge=e[sel],update_time=t[sel],gap=gap,recency=q['time']-t[sel],activity=counts[node],degree=len(degree[node]),memory_norm=float(h.norm()),message_norm=float(x.norm()),gate=float(z.mean()),reset=float(r.mean()),gate_sd=float(z.std()),native_error=abs(native-f),gru_error=float((post-memory[node]).abs().max()),j_error=float((fd-J@v).abs().max()),gradient_fd=check,dose_error=fd_error,hybrid_low=float(minus.square().sum()),hybrid_high=float(plus.square().sum()),hybrid_relative=float((plus.T@plus-minus.T@minus).norm()/(minus.T@minus).norm())))
            for key,val in [('h',h),('post',post),('x',x),('J',J),('G',J.T@J),('fixedG',jf.T@jf),('z',z),('r',r),('g',gg),('V',V),('y',signed**2)]:put(key,val)
    pd.DataFrame(rows).to_csv(dest/'observations.csv',index=False)
    np.savez(dest/'observations.npz',**{k:np.stack(v) for k,v in arrays.items()},W=cell.weight_hh.numpy())
    assert old==parameter_hash(m)
    (dest/'audit.json').write_text(json.dumps(dict(checkpoint=ck,seconds=time.monotonic()-start,skipped=list(map(int,skips)),weight_hash=old),indent=2))
if __name__=='__main__':collect(int(sys.argv[1]),'--pilot' in sys.argv)
