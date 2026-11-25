"""Complete raw-feature intervention for registered donor events across native commits."""
import argparse
from functools import lru_cache
import hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from depth_graph import EXP,ROOT,LOOKBACK,digest,msg_rows,js
sys.path.insert(0,str(EXP/'autonomous_tgn_feature_explainer_fex3/source'))
import model_data as m3

@lru_cache(1)
def dataset():return m3.Dataset()
@lru_cache(3)
def net_record(seed):
    net,rec=m3.model(dataset(),seed,1985,'cpu')
    assert rec['step']==1985 and rec['precision']=='repaired-mask full-float64' and rec['parameter_hash']==m3.parameter_hash(net)
    assert all(not p.requires_grad for p in net.parameters())
    assert net.edge_raw_features.data_ptr()==net.embedding_module.edge_features.data_ptr()
    return net,rec
@lru_cache(1)
def roster():
    path=ROOT/'cohort.csv'
    assert digest(path)==json.loads((ROOT/'locks/cohort.json').read_text())['cohort_sha256']
    return pd.read_csv(path)
def store(seed):return ROOT/'contexts'/f'seed{seed}'
def cache(seed,split):
    start=time.perf_counter();data=dataset();net,rec=net_record(seed)
    out=store(seed);out.mkdir(parents=True,exist_ok=True)
    df=roster().query('split==@split').drop_duplicates('query').sort_values('batch')
    finder=data.finder(pd.concat([data.train,data.val,data.test]));net.set_neighbor_finder(finder)
    groups=data.train_batches+data.val_batches+data.batches(data.test)
    todo={};packs={};rows=[];replay=0.;capture=0.
    for q in df.to_dict('records'):
        eid=q['query'];b=int(q['batch'])
        with np.load(ROOT/'traces'/f'q{eid}.npz') as z:
            packs[eid]={k:z[k] for k in z if not k.startswith('i')}
            for j in range(b-LOOKBACK,b):todo.setdefault(j,[]).append((q,z[f'i{j}']))
    memory,last=m3.empty(net)
    with torch.no_grad():
        for j,group in enumerate(groups[:int(df.batch.max())]):
            tic=time.perf_counter();prior,old=memory,last;memory,last=m3.replay_step(net,prior,old,group);replay+=time.perf_counter()-tic
            if j not in todo:continue
            tic=time.perf_counter();n,p,e,t=msg_rows(group)
            for q,ix in todo[j]:
                b=int(q['batch']);eid=int(q['query']);reg=packs[eid];u=n[ix];v=p[ix];evt=e[ix]
                prefix=f'g{j}_'
                for k,val in dict(nodes=u,peers=v,events=evt,h=prior[u].numpy(),p=prior[v].numpy(),post=memory[u].numpy(),gap=t[ix]-old[u].numpy()).items():reg[prefix+k]=val
                if j==b-1:
                    for l in [0,1,2]:reg[f'base{l}']=memory[reg[f'nodes{l}']].numpy()
                    for k in ('source','destination','time','query','batch'):reg[k]=np.asarray(q[k])
                    original=m3.native(net,memory,q);reg['native_logit']=np.asarray(original)
                    file=out/f'q{eid}.npz';np.savez_compressed(file,**reg)
                    rows.append(dict(query=eid,seed=seed,split=split,native_logit=original,captured_records=sum(len(v) for k,v in reg.items() if k.startswith('g') and k.endswith('_nodes')),file_sha256=digest(file)))
                    del packs[eid]
            capture+=time.perf_counter()-tic
    assert not packs
    pd.DataFrame(rows).to_csv(out/f'{split}_cache.csv',index=False)
    js(out/f'{split}_cost.json',dict(checkpoint=rec,weight_hash=m3.parameter_hash(net),replay_seconds=replay,capture_seconds=capture,total_seconds=time.perf_counter()-start,cost_scope='one complete replay from reset through final scheduled query, shared by all selected donors',max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

@lru_cache(4)
def cached_base(seed,query):
    tic=time.perf_counter();net,_=net_record(seed)
    with np.load(store(seed)/f'q{query}.npz') as file:arr={k:file[k] for k in file}
    ctx=m3.Context(net,None,arr,None,arrays=arr)
    orig={0:ctx.base[0]}
    with torch.no_grad():
        for l in (1,2):
            st,nt,ef,mask=ctx.static[l]
            orig[l]=net.embedding_module.aggregate(l,ctx.base[l],st,orig[l-1].reshape(-1,10,172),nt,ef,mask)[0]
    return net,arr,ctx,orig,time.perf_counter()-tic

class HistoricalFeatures:
    def __init__(self,seed,query,events):
        tic=time.perf_counter();net,a,ctx,self.fixed,self.base_load_seconds=cached_base(seed,query)
        self.events=tuple(map(int,events));self.level=len(self.events);self.net=net;self.query=query;self.ctx=ctx
        assert self.level in (1,2) and len(set(self.events))==self.level
        reg=roster().query('query==@query')
        assert set(self.events)<=set(reg.event)
        self.x=net.edge_raw_features[list(self.events)].clone().flatten()
        self.ref=m3.event_reference(seed).repeat(self.level)
        self.native=float(a['native_logit'])
        self.blocks=[];active_nodes={};rawmap={e:i+1 for i,e in enumerate(self.events)}
        self.trace_records=[]
        for j in range(int(a['batch'])-LOOKBACK,int(a['batch'])):
            prefix=f'g{j}_';n,p,e=(a[prefix+k] for k in ('nodes','peers','events'))
            act=np.isin(e,self.events)|np.isin(n,list(active_nodes))|np.isin(p,list(active_nodes))
            if not act.any():continue
            n,p,e=n[act],p[act],e[act];h,ph,post=(torch.from_numpy(a[prefix+k][act]) for k in ('h','p','post'))
            gap=torch.from_numpy(a[prefix+'gap'][act])
            te=net.time_encoder(gap[:,None]).squeeze(1);features=net.edge_raw_features[e]
            ix=torch.tensor([active_nodes.get(int(u),0) for u in n]);ip=torch.tensor([active_nodes.get(int(v),0) for v in p]);ie=torch.tensor([rawmap.get(int(v),0) for v in e])
            self.blocks.append((ix,ip,ie,h,ph,post,te,features))
            self.trace_records.extend(dict(batch=j,node=int(u),partner=int(v),selected_event=int(ev),own_parent=int(hu),partner_parent=int(hp)) for u,v,ev,hu,hp in zip(n,p,e,ix,ip))
            offset=len(self.trace_records)-len(n)+1
            active_nodes.update({int(u):offset+i for i,u in enumerate(n)})
        self.memix={l:torch.tensor([active_nodes.get(int(u),0) for u in a[f'nodes{l}']]) for l in [0,1,2]}
        self.edgeix={l:torch.from_numpy(np.vectorize(lambda ev:rawmap.get(int(ev),0),otypes=[np.int64])(a[f'edges{l}'])) for l in (1,2)}
        self.active={}
        child=self.memix[0]>0
        for l in (1,2):
            ax=(self.memix[l]>0)|(self.edgeix[l]>0).any(1)|child.reshape(-1,10).any(1)
            self.active[l]=torch.nonzero(ax).flatten();child=ax
        self.slots=[int(sum((x==i).sum() for x in self.edgeix.values())) for i in range(1,self.level+1)]
        self.recipients=sorted(set(r['node'] for r in self.trace_records if r['selected_event'] in self.events))
        self.build_seconds=time.perf_counter()-tic
    def __call__(self,x,memory=True,readout=True,return_states=False):
        if x.ndim!=2 or x.shape[1]!=172*self.level or x.dtype!=torch.float64:raise ValueError('expected float64 [B,172*events]')
        b=len(x);zero=x.new_zeros(b,1,172);change=torch.cat((zero,(x-self.x).reshape(b,self.level,172)),1)
        history=zero
        for ih,ip,ie,h,p,post,te,features in self.blocks:
            if memory:
                own=h+history[:,ih];peer=p+history[:,ip];edge=features+change[:,ie]
                inp=torch.cat([own,peer,edge,te.expand_as(own)],2)
                curr=self.net.memory_updater.memory_updater(inp.flatten(0,1),own.flatten(0,1)).reshape_as(own)-post
            else:curr=x.new_zeros((b,len(ih),172))
            history=torch.cat([history,curr],dim=1)
        z=self.ctx.base[0]+history[:,self.memix[0]]
        for l in (1,2):
            ix=self.active[l]
            if not len(ix):z=self.fixed[l].expand(b,-1,-1);continue
            st,nt,ef,mask=self.ctx.static[l]
            def expand(val):return val[ix].expand(b,*val[ix].shape).flatten(0,1)
            raw=expand(ef)
            if readout:raw=raw+change[:,self.edgeix[l][ix]].reshape(-1,10,172)
            here=self.ctx.base[l][ix]+history[:,self.memix[l][ix]]
            emb,_=self.net.embedding_module.aggregate(l,here.flatten(0,1),expand(st),z.reshape(b,-1,10,172)[:,ix].reshape(-1,10,172),expand(nt),raw,expand(mask))
            z=self.fixed[l].expand(b,-1,-1).index_copy(1,ix,emb.reshape(b,len(ix),172))
        logits=self.net.affinity_score(z[:,0],z[:,1]).ravel()+x[:,0]*0.
        return (logits,history[:,1:]) if return_states else logits

def load_context(seed,query,events):
    return HistoricalFeatures(int(seed),int(query),events)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('phase',choices=['cache']);cli.add_argument('seed',type=int);cli.add_argument('split',choices=['dev','test'])
    a=cli.parse_args();torch.set_num_threads(1);cache(a.seed,a.split)
