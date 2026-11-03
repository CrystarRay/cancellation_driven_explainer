"""Official TempME motif model trained through a native-host attention adapter."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch_scatter import scatter

HERE = Path(__file__).resolve().parent
SOURCE = Path('/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/sources/TempME')
sys.path.insert(0, str(HERE/'deps'))
sys.path.insert(0, str(HERE.parent/'agop_memory_event_bridge_v1'))
from bridge import Pilot, read, write, FullMaskGradient
from gates import RecordingFinder

def load_module(name, path, package=False):
    spec = importlib.util.spec_from_file_location(name, path,
            submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

utils = load_module('tempme_official_utils', SOURCE/'utils/__init__.py', True)
model_namespace = {'__name__':'tempme_official_model'}
model_text = (SOURCE/'models/explainer.py').read_text()
assert model_text.count('from utils import get_null_distribution') == 1
exec(compile(model_text.replace('from utils import get_null_distribution',
     'from tempme_official_utils import get_null_distribution'),
     str(SOURCE/'models/explainer.py'), 'exec'), model_namespace)
TempME = model_namespace['TempME']
CATEGORIES = [(1,2,1),(1,2,2),(1,2,3),(1,2,0),(1,3,1),(1,3,3),
              (1,3,2),(1,3,0),(1,1,3),(1,1,2),(1,1,1),(1,1,0)]

def make_finder(events, n_nodes, shuffle=False):
    adj=[[] for _ in range(n_nodes)]
    endpoints=events[['u','i']].to_numpy()
    if shuffle:
        endpoints=endpoints[np.random.permutation(len(endpoints))]
    for (u,v),eid,ts in zip(endpoints,events['idx'],events.ts):
        adj[u].append((v,eid,ts)); adj[v].append((u,eid,ts))
    return utils.NeighborFinder(adj)

def motifs(finder, root, timestamp):
    # Recent first-hop neighborhood; subsequent motif steps use the original sampler.
    ns, es, ts = finder.find_before(root, timestamp)[:3]
    n=np.zeros((1,10),dtype=np.int64); e=n.copy(); t=np.zeros((1,10),dtype=np.float32)
    if len(ns):
        count=min(10,len(ns)); n[0,-count:]=ns[-count:]; e[0,-count:]=es[-count:]; t[0,-count:]=ts[-count:]
    sub=([n],[e],[t])
    nodes, edges, times, anonymous=finder.find_k_walks(10,np.array([root]),3,sub)
    category=np.array([CATEGORIES.index(tuple(a)) for a in anonymous.reshape(-1,3)],dtype=np.int64).reshape(1,-1,1)
    assert (times[edges>0] < timestamp).all()
    counts=np.zeros((*edges.shape,3),dtype=np.float32)
    for pos in range(3):
        # Same count as official one-hot/reduce/gather, without the huge dense axis.
        counts[...,pos]=(edges[...,None] == edges[:,None,None,:,pos]).sum(-1)
    return (nodes,edges,times,category,np.zeros_like(category,dtype=float)),counts

@contextmanager
def attention_gate(model, gates):
    stack=[]; old_finder=model.ngh_finder
    model.set_neighbor_finder(RecordingFinder(old_finder,stack))
    saved=[]
    for layer in model.embedding_module.attention_models:
        mha=layer.multi_head_target; original=mha.forward
        def forward(*args, _original=original, _mha=mha, **kwargs):
            ids=stack.pop(); w=gates[torch.as_tensor(ids)].repeat_interleave(_mha.num_heads,dim=0).unsqueeze(-1)
            native_bmm=torch.bmm; calls=[]
            def weighted_bmm(a,b,**kw):
                assert a.shape[1] == 1 and a.shape[2] == w.shape[1] and b.shape[:2] == w.shape[:2]
                calls.append(1)
                return native_bmm(a,b*w,**kw)
            torch.bmm=weighted_bmm
            try:
                result=_original(*args,**kwargs)
                assert len(calls)==1
                return result
            finally:
                torch.bmm=native_bmm
        saved.append((mha,original)); mha.forward=forward
    try:
        yield
        assert not stack
    finally:
        for mha,original in saved: mha.forward=original
        model.set_neighbor_finder(old_finder)

def predict(p, pair, state, timestamp, gates=None, gradient=False):
    with p.finder(()), p.replay.bind(*state), (FullMaskGradient() if gradient else torch.no_grad()):
        p.model.embedding_module.atten_weights_list=[]
        def call():
            return p.model.get_prob(np.array([pair[0]]),np.array([pair[1]]),np.array([timestamp]),logit=True)[0].reshape(())
        if gates is None: return call()
        with attention_gate(p.model,gates): return call()

def split_pairs(p):
    rng=np.random.default_rng(20261103)
    anchors={c['anchor'] for c in read(HERE/'FIXTURE.json')['cases']}
    hist=p.events.iloc[:p.start]
    known=set(zip(hist.u,hist.i))
    rows=hist.iloc[-2000:]
    positive=sorted({(int(u),int(v)) for u,v in zip(rows.u,rows.i) if u not in anchors and v not in anchors})
    selected=[positive[i] for i in rng.permutation(len(positive))[:80]]
    destinations=sorted(set(hist.i)-anchors)
    negative=[]
    for u,v in selected:
        while True:
            w=int(rng.choice(destinations))
            if (u,w) not in known and (u,w) not in negative: break
        negative.append((u,w))
    train=selected[:64]+negative[:64]; val=selected[64:]+negative[64:]
    assert not set(train)&set(val)
    return train,val

def event_scores(explainer, item, training):
    scores=[]; indices=[]; regularization=[]
    for walks,counts in item['motifs']:
        prob=explainer(walks,np.array([item['timestamp']]),counts)
        regularization.append(explainer.kl_loss(prob,walks,target=.3))
        scores.append(prob.expand(-1,-1,3).reshape(-1))
        indices.append(torch.as_tensor(walks[1].reshape(-1),dtype=torch.long))
    out=scatter(torch.cat(scores),torch.cat(indices),dim=0,
                dim_size=explainer.edge_raw_embed.num_embeddings,reduce='max')
    if training: out=explainer.concrete_bern(out,True)
    out=out*torch.arange(len(out)).ne(0)
    return out,sum(regularization)

def main():
    torch.set_num_threads(1); torch.manual_seed(20261103); np.random.seed(20261103); random.seed(20261103)
    start=time.perf_counter(); p=Pilot(); p.model.requires_grad_(False)
    fixture=read(HERE/'FIXTURE.json')
    output=HERE/'tempme'; output.mkdir(exist_ok=True)
    train_pairs,val_pairs=split_pairs(p)
    train_time=float((p.events.iloc[p.start-1].ts+p.events.iloc[p.start].ts)/2)
    assert train_time < p.timestamp
    state=(p.initial['memory'],p.initial['last_update'])
    past=p.events.iloc[:p.start]
    train_finder=make_finder(past,p.model.n_nodes)
    null_finder=make_finder(past,p.model.n_nodes,shuffle=True)
    counts=np.zeros(12)
    for pair in train_pairs:
        for root in pair:
            walks,_=motifs(null_finder,root,train_time)
            counts+=np.bincount(walks[3].ravel(),minlength=12)
    prior=counts/counts.sum()
    model_namespace['get_null_distribution']=lambda data_name:dict(enumerate(prior))
    base=SimpleNamespace(n_feat_th=p.model.node_raw_features,e_feat_th=p.model.edge_raw_features,
            node_raw_features=torch.nn.Embedding.from_pretrained(p.model.node_raw_features,freeze=True),
            edge_raw_features=torch.nn.Embedding.from_pretrained(p.model.edge_raw_features,freeze=True))
    explainer=TempME(base,'tgn','wikipedia',40,64,device='cpu')
    items=[]
    for pair in train_pairs+val_pairs:
        item={'pair':pair,'timestamp':train_time,'motifs':[motifs(train_finder,r,train_time) for r in pair]}
        item['original']=float(predict(p,pair,state,train_time)); items.append(item)
    write(output/'TRAINING_INPUTS.json',{'training_pairs':train_pairs,'validation_pairs':val_pairs,
          'timestamp':train_time,'prior':prior.tolist(),'original_logits':[x['original'] for x in items]})
    torch.save(items,output/'training_inputs.pt')
    # Independent all-one and mask directional derivative qualification.
    check=[]
    for item in items[:3]:
        unity=torch.ones(len(p.model.edge_raw_features))
        z=float(predict(p,item['pair'],state,train_time,unity))
        assert z==item['original'],(z,item['original'])
        ids=np.unique(np.concatenate([m[0][1].ravel() for m in item['motifs']]))
        ids=ids[ids>0]
        x=torch.full((len(ids),),.8,requires_grad=True)
        gates=unity.index_copy(0,torch.as_tensor(ids),x)
        value=predict(p,item['pair'],state,train_time,gates,True)
        g=torch.autograd.grad(value,x)[0]
        direction=g/g.norm().clamp_min(1e-12)
        ad=float(g@direction); eps=.001
        plus=unity.index_copy(0,torch.as_tensor(ids),x.detach()+eps*direction)
        minus=unity.index_copy(0,torch.as_tensor(ids),x.detach()-eps*direction)
        fd=float((predict(p,item['pair'],state,train_time,plus)-predict(p,item['pair'],state,train_time,minus))/(2*eps))
        ok=abs(ad-fd)<=.01+.03*abs(ad)
        check.append({'pair':item['pair'],'unity_error':z-item['original'],'ad':ad,'fd':fd,'pass':ok})
    write(output/'ADAPTER_CHECK.json',check)
    assert all(x['pass'] for x in check),check
    optimizer=torch.optim.Adam([v for v in explainer.parameters() if v.requires_grad],lr=.001)
    best=float('inf'); log=[]
    for epoch in range(30):
        epstart=time.perf_counter(); explainer.train(); losses=[]
        for index in np.random.permutation(128):
            item=items[index]; optimizer.zero_grad()
            weights,reg=event_scores(explainer,item,True)
            z=predict(p,item['pair'],state,train_time,weights,True)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(z,z.new_tensor(float(item['original']>0)))+.5*reg
            assert torch.isfinite(loss)
            loss.backward()
            assert all(v.grad is None or torch.isfinite(v.grad).all() for v in explainer.parameters())
            optimizer.step(); losses.append(float(loss.detach()))
        explainer.eval(); val=[]
        with torch.no_grad():
            for item in items[128:]:
                weights,reg=event_scores(explainer,item,False)
                z=predict(p,item['pair'],state,train_time,weights)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(z,z.new_tensor(float(item['original']>0)))+.5*reg
                val.append(float(loss))
        row={'epoch':epoch+1,'training_loss':float(np.mean(losses)),
             'validation_loss':float(np.mean(val)), 'seconds':time.perf_counter()-epstart}
        log.append(row); print(json.dumps(row),flush=True)
        torch.save(explainer.state_dict(),output/f'epoch_{epoch+1:02d}.pt')
        if row['validation_loss'] < best: best=row['validation_loss']; best_epoch=epoch+1
    write(output/'TRAINING_LOG.json',{'epochs':log,'best_epoch':best_epoch,'seconds':time.perf_counter()-start})
    explainer.load_state_dict(torch.load(output/f'epoch_{best_epoch:02d}.pt',weights_only=True)); explainer.eval()
    finder=make_finder(p.events.iloc[:p.stop],p.model.n_nodes)
    for c in fixture['cases']:
        item={'pair':(c['source'],c['destination']),'timestamp':p.timestamp,
              'motifs':[motifs(finder,r,p.timestamp) for r in (c['source'],c['destination'])]}
        with torch.no_grad(): weights,_=event_scores(explainer,item,False)
        scores={e:float(weights[e]) for e in c['events']}
        order=sorted(c['events'],key=lambda e:(-scores[e],e))
        covered=set(np.concatenate([m[0][1].ravel() for m in item['motifs']]).tolist())
        write(output/(c['id']+'.json'),{'case':c,'method':'tempme_adapted_smalltrain',
              'selections':{str(k):sorted(order[:k]) for k in (2,4,6)},'scores':scores,
              'covered_candidates':sorted(covered&set(c['events'])),'best_epoch':best_epoch})
    print(json.dumps({'done':20,'seconds':time.perf_counter()-start}),flush=True)

if __name__=='__main__': main()
