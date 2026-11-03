"""MemExplainer LRP operations on the frozen host's computation graph."""
from collections import defaultdict
import inspect
import itertools
import json
from pathlib import Path
import textwrap
import time
import types
import numpy as np
import torch
import torch.nn.functional as F
from mem_smoke import setup, bind, HERE
from modules.embedding_module import CustomMultiHeadAttention
from utils.attribution import compute_edge_memory_contributions

def native_scores(q,k,mask):
    b,h,l,d=q.shape; s=k.shape[2]
    q=q.float().reshape(b*h,l,d)*float(d**-.5); k=k.float().reshape(b*h,s,d)
    return torch.baddbmm(mask.float().reshape(b*h,l,s),q,k.transpose(-2,-1)).reshape(b,h,l,s).double()

def patch_attention():
    source=textwrap.dedent(inspect.getsource(CustomMultiHeadAttention.forward_withcontribution))
    old='attn_weights_pre_softmax = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)'
    assert source.count(old)==1
    source=source.replace(old,'attn_weights_pre_softmax = native_scores(Q, K, attn_mask)\n    attn_mask = None')
    # Padding is a fixed softmax offset, not an input attributed to q or k.
    # Use unmasked dot-product normalization for the q/k product allocation;
    # its relevance is still determined by the actual native masked attention.
    old='Q_attention,K_attention=self.matrix_multiply_contribution_ratio(Q,K,attn_weights_pre_softmax,attn_weights,True, 1/self.head_dim ** 0.5)'
    assert source.count(old)==1
    source=source.replace(old,'Q_attention,K_attention=self.matrix_multiply_contribution_ratio(Q,K,torch.matmul(Q,K.transpose(-2,-1))/(self.head_dim ** 0.5),attn_weights,True, 1/self.head_dim ** 0.5)')
    ns=dict(CustomMultiHeadAttention.forward_withcontribution.__globals__)
    ns['native_scores']=native_scores
    exec(compile(source,'mem_host_attention_adapter','exec'),ns)
    CustomMultiHeadAttention.forward_withcontribution=ns['forward_withcontribution']
    (HERE/'mem_attention_adapter.py.txt').write_text(source)

def native_merge(layer,x,y):
    joined=torch.cat((x,y),dim=-1).float()
    return F.linear(F.relu(F.linear(joined,layer.fc1.weight.float(),layer.fc1.bias.float())),
                    layer.fc2.weight.float(),layer.fc2.bias.float())

def share(c, out, relevance):
    ratio=torch.where(out[:,None,:]!=0,c.double()/out[:,None,:].double(),torch.zeros_like(c,dtype=torch.float64))
    return torch.einsum('bio,bo->bi',ratio,relevance.double())

def trace(m,nodes,times,depth):
    x=m.memory.memory[nodes].float()+m.node_raw_features[nodes].float()
    cache={'nodes':nodes,'x':x,'depth':depth}
    if depth==0: return x,cache
    ns,es,ts=m.neighbor_finder.get_temporal_neighbor(nodes,times,n_neighbors=10)
    child,sub=trace(m,ns.ravel(),ts.ravel(),depth-1)
    st=m.time_encoder(torch.zeros((len(nodes),1))).float()
    nt=m.time_encoder(torch.from_numpy(times[:,None]-ts).float()).float()
    q=torch.cat((x[:,None,:],st),-1).permute(1,0,2)
    key=torch.cat((child.reshape(len(nodes),10,-1),m.edge_raw_features[es],nt),-1).permute(1,0,2)
    layer=m.embedding_module.attention_models[depth-1]
    mask=torch.from_numpy(np.where(es==0,-1e10,0.).astype(np.float32))[:,None,:].repeat(2,1,1)
    attn,_=layer.multi_head_target(q,key,key,attn_mask=mask)
    attn=attn.squeeze(0)
    out=native_merge(layer.merger,attn,x)
    cache.update(neighbors=ns,edges=es,q=q,key=key,mask=mask,attn=attn,output=out,child=sub)
    return out,cache

def attribute(m,cache,relevance,events,memrel,checks):
    nodes=cache['nodes']; x=cache['x']; depth=cache['depth']
    if depth==0:
        for i,node in enumerate(nodes):
            # Node features are zero for this frozen Wikipedia asset.
            assert not bool(m.node_raw_features[node].ne(0).any())
            memrel[int(node)]+=relevance[i].double()
        return
    layer=m.embedding_module.attention_models[depth-1]
    native_out=cache['output']
    z,ca,cs=layer.merger.forward_with_contributions(cache['attn'],x)
    ra=share(ca,z,relevance); rx=share(cs,z,relevance)
    custom=m.embedding_module.custom_attention_models[depth-1]
    custom.double()
    out,_,cq,ck,cv=custom.forward_withcontribution(cache['q'],cache['key'],cache['key'],
                     attn_mask=cache['mask'].reshape(len(nodes),2,1,10))
    err=float((out.squeeze(0)-cache['attn']).abs().max())
    checks.append(err)
    assert err<1e-4,err
    # Returned attention matrices are ratios (columns sum approximately to one).
    rq=torch.einsum('lbid,bd->lbi',cq.double(),ra).squeeze(0)
    rk=torch.einsum('lbid,bd->lbi',(ck+cv).double(),ra).permute(1,0,2)
    rx=rx+rq[:,:172]
    for i,node in enumerate(nodes):
        assert not bool(m.node_raw_features[node].ne(0).any())
        memrel[int(node)]+=rx[i]
        for slot,e in enumerate(cache['edges'][i]):
            events[int(e)]+=float(rk[i,slot,172:].sum()+rq[i,172:].sum()/10)
    attribute(m,cache['child'],rk[:,:,:172].reshape(-1,172),events,memrel,checks)

def record_memory(f,events,m):
    bind(m,f['initial']['memory'],f['initial']['last_update'])
    message_dict={}; memory_dict={}; trace_dict={}
    start=time.perf_counter()
    for bi,offset in enumerate(range(f['start'],f['stop'],200)):
        batch=events.iloc[offset:offset+200]
        src,dst,ts,ids=(batch[c].to_numpy() for c in ('u','i','ts','idx'))
        us,sm=m.get_raw_messages(src,None,dst,None,ts,ids)
        ud,dm=m.get_raw_messages(dst,None,src,None,ts,ids)
        messages=defaultdict(list)
        for n in us: messages[n].extend(sm[n])
        for n in ud: messages[n].extend(dm[n])
        unique=np.unique(np.concatenate((us,ud)))
        # Keep the original complete-batch GEMM shape for bitwise native updates.
        newmem,newlast=m.get_updated_memory_without_contribution(unique,messages)
        # Each chunk reads the unchanged pre-batch memory.
        for j in range(0,len(unique),16):
            group=unique[j:j+16]
            updated,last,local,_,_=m.get_updated_memory(group,messages,{}, {}, {})
            for node,records in local.items():
                assert len(records)==1
                message_dict.setdefault(node,{})[bi+1]=next(iter(records.values()))
        bind(m,newmem,newlast)
        print(json.dumps({'stage':'memory','batch':bi+1,'seconds':time.perf_counter()-start}),flush=True)
    assert torch.equal(m.memory.memory,f['full_memory'])
    assert torch.equal(m.memory.last_update,f['full_last'])
    return message_dict

def main():
    patch_attention(); f,events,m=setup(); m.float(); m.eval()
    original_finder=m.neighbor_finder.get_temporal_neighbor
    def host_neighbors(*args,**kwargs):
        ns,es,ts=original_finder(*args,**kwargs)
        # The fixed host pads on the right; the upstream MemExplainer pads left.
        for i in range(len(es)):
            count=int(np.count_nonzero(es[i]))
            if count and count<es.shape[1]:
                for array in (ns,es,ts):
                    values=array[i,-count:].copy(); array[i]=0; array[i,:count]=values
        return ns,es,ts
    m.neighbor_finder.get_temporal_neighbor=host_neighbors
    outdir=HERE/'mem'; outdir.mkdir(exist_ok=True)
    started=time.perf_counter()
    with torch.no_grad():
        messages=record_memory(f,events,m)
        parity=[]
        for c,zref in zip(f['cases'],f['logits']):
            begin=time.perf_counter()
            # Preserve native joint source/destination/padding batch and mask order.
            nodes=np.array([c['source'],c['destination'],0]); times=np.full(3,f['timestamp'])
            embedded,tree=trace(m,nodes,times,2)
            z=float(native_merge(m.affinity_score,embedded[0:1],embedded[1:2]).reshape(()))
            assert abs(z-zref)<1e-4,(c['id'],z,zref)
            decoder,rs,rd=m.affinity_score.forward_with_contributions(embedded[0:1],embedded[1:2])
            relevance=torch.zeros((3,172),dtype=torch.float64)
            relevance[0]=rs[0,:,0]; relevance[1]=rd[0,:,0]
            event_relevance=defaultdict(float)
            memory_relevance=defaultdict(lambda:torch.zeros(172,dtype=torch.float64))
            attention_checks=[]
            attribute(m,tree,relevance,event_relevance,memory_relevance,attention_checks)
            memory_total=sum(float(r.sum()) for r in memory_relevance.values())
            conservation_before=sum(event_relevance.values())+memory_total-float(decoder)
            for node,r in memory_relevance.items():
                if not r.ne(0).any() or node not in messages: continue
                contributions=compute_edge_memory_contributions(node,0,messages,r[:,None],5)
                for e,val in contributions.items(): event_relevance[int(e)]+=float(val.reshape(()))
            scores={e:event_relevance[e] for e in c['events']}
            assert np.isfinite(list(event_relevance.values())).all()
            p=1/(1+np.exp(-zref)); selections={}
            for k in (2,4,6):
                choices=[]
                for kept in itertools.combinations(c['events'],k):
                    predicted=zref-sum(scores[e] for e in c['events'] if e not in kept)
                    kl=float(np.logaddexp(0,predicted)-np.logaddexp(0,zref)-p*(predicted-zref))
                    choices.append((kl,kept))
                selections[str(k)]=list(min(choices)[1])
            result={'case':c,'method':'memexplainer_host_adapted','selections':selections,
                  'scores':scores,'attributions':event_relevance,'native_logit':zref,'adapter_logit':z,
                  'conservation_before_backtracking':conservation_before,
                  'sum_event_attribution':sum(event_relevance.values()),
                  'max_attention_parity_error':max(attention_checks),'depth':5,
                  'seconds':time.perf_counter()-begin}
            (outdir/(c['id']+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            parity.append({'query':c['id'],'error':abs(z-zref),'conservation':conservation_before})
            print(json.dumps({'stage':'query','id':c['id'],'seconds':time.perf_counter()-begin,
                              'error':abs(z-zref),'conservation':conservation_before}),flush=True)
    (outdir/'AUDIT.json').write_text(json.dumps({'state_exact':True,'parity':parity,
                   'total_seconds':time.perf_counter()-started},indent=2)+'\n')

if __name__=='__main__': main()
