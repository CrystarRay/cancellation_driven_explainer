"""Frozen native predictors and the bounded CollegeMsg training path."""
from data import *
import sys,time,resource
import torch
from sklearn.metrics import roc_auc_score,average_precision_score
sys.path.insert(0,str(Q))
from TGNNmodels.xgraph.models.ext.tgat.module import TGAN
from TGNNmodels.xgraph.models.ext.tgat.graph import NeighborFinder
sys.path.insert(0,str(EXP/'temporal_concept_encoding_utilization_v1/source/vendor'))
from tgn.model.tgn import TGN as RepairedTGN
AUTHOR=Path(os.environ.get('XMODEL_TGN_VENDOR','/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/sources/TGNNSHAP/Explainers/External/tgnnexplainer'))
torch.set_num_threads(1)
def finder(frame,n):
    adj=[[] for _ in range(n)]
    for u,v,t,e in frame[['u','i','ts','e_idx']].itertuples(index=False,name=None):
        adj[u].append((v,e,t));adj[v].append((u,e,t))
    return NeighborFinder(adj,uniform=False)
def make(ds,arch,df,x,n,nd):
    torch.manual_seed(7821);torch.set_default_dtype(torch.float32)
    if arch=='TGAT':
        net=TGAN(nd,n,x,device='cpu',num_layers=2,n_head=2,num_neighbors=10,drop_out=0.)
    else:
        klass=RepairedTGN
        if ds=='reddit':
            sys.path.insert(0,str(AUTHOR))
            from tgnnexplainer.xgraph.models.ext.tgn.model.tgn import TGN
            klass=TGN
        net=klass(nd,n,x,torch.device('cpu'),n_layers=2,n_heads=2,dropout=0,use_memory=True,memory_update_at_start=True,memory_dimension=x.shape[1],message_dimension=100,message_function='identity',embedding_module_type='graph_attention',n_neighbors=10,aggregator_type='last',memory_updater_type='gru')
        if ds=='uci':net=net.double()
    return net
def checkpoint(ds,arch):
    return ROOT/f'assets/{arch}_uci.pt' if ds=='uci' else MODEL/f'checkpoints/{arch.lower()}_{"wikipedia" if ds=="wiki" else ds}_best.pth'
def batches(df):
    # Original 200-event boundaries, starting anew at each temporal split.
    return [tuple(df[c].to_numpy()[j:j+200] for c in ['u','i','ts','e_idx']) for j in range(0,len(df),200)]
def parts(df):
    a,b=np.quantile(df.ts,[.7,.85])
    return [df[df.ts<=a],df[(df.ts>a)&(df.ts<=b)],df[df.ts>b]]
def update_info(batch):
    u,v,t,e=batch;both=np.r_[u,v];nodes,rev=np.unique(both[::-1],return_index=True);pos=len(both)-1-rev
    return nodes,np.r_[v,u][pos],np.r_[t,t][pos],np.r_[e,e][pos]
def commit(net,mem,last,batch,edge=None):
    nodes,peer,t,e=update_info(batch);tt=torch.as_tensor(t,dtype=mem.dtype)
    te=net.time_encoder((tt-last[nodes])[:,None]).squeeze(1);feats=net.edge_raw_features if edge is None else edge
    post=net.memory_updater.memory_updater(torch.cat([mem[nodes],mem[peer],feats[e],te],1),mem[nodes])
    return mem.index_copy(0,torch.tensor(nodes),post), last.index_copy(0,torch.tensor(nodes),tt)
def scores(net,arch,u,v,t,mem=None,original_mask=False):
    if arch=='TGAT':return net(u,v,t).reshape(-1)
    def evalgroup(us,vs,ts):
        # QIEA get_prob uses a padding endpoint as its third node.
        nodes=np.r_[us,vs,np.zeros(len(us),int)] if original_mask else np.r_[us,vs]
        times=np.tile(ts,3 if original_mask else 2)
        net.embedding_module.atten_weights_list=[]
        z=net.embedding_module.compute_embedding(mem,nodes,times,n_layers=2,n_neighbors=10)
        return net.affinity_score(z[:len(us)],z[len(us):2*len(us)]).reshape(-1)
    if original_mask:return torch.cat([evalgroup(u[i:i+1],v[i:i+1],t[i:i+1]) for i in range(len(u))])
    return evalgroup(u,v,t)
def metrics(y,yp,yn):
    labels=np.r_[np.ones(len(yp)),np.zeros(len(yn))];a=np.r_[yp,yn]
    return dict(auc=roc_auc_score(labels,a),ap=average_precision_score(labels,a),accuracy=np.mean((a>=0)==labels),n_positive=len(yp),score_q=np.quantile(a,[0,.1,.5,.9,1]),ids=y,pos=yp,neg=yn)
def negative(rng,pool,v):
    z=rng.choice(pool,len(v));bad=z==v
    while bad.any():z[bad]=rng.choice(pool,bad.sum());bad=z==v
    return z
def training_eval(net,arch,groups,pool,seed):
    rng=np.random.default_rng(seed);lastpart=groups[-1];chosen=set(np.linspace(0,sum(len(g[0]) for g in lastpart)-1,256,dtype=int));yp=[];yn=[];ids=[];offset=0;net.eval()
    if arch=='TGN':mem=torch.zeros_like(net.memory.memory);last=torch.zeros_like(net.memory.last_update)
    else:mem=last=None
    with torch.no_grad():
        for ip,bg in enumerate(groups):
            for batch in bg:
                u,v,t,e=batch
                if ip==len(groups)-1:
                    ix=[i for i in range(len(u)) if i+offset in chosen];offset+=len(u)
                    if ix:
                        neg=negative(rng,pool,v[ix]);yp.extend(scores(net,arch,u[ix],v[ix],t[ix],mem).tolist());yn.extend(scores(net,arch,u[ix],neg,t[ix],mem).tolist());ids.extend(e[ix])
                if arch=='TGN':mem,last=commit(net,mem,last,batch)
    return metrics(ids,yp,yn)
def train(arch):
    df,x,n=load('uci');splits=parts(df);nd=finder(df,len(n));net=make('uci',arch,df,x,n,nd);opt=torch.optim.Adam(net.parameters(),lr=.003)
    groups=[batches(s) for s in splits];rng=np.random.default_rng(7821);pool=np.unique(splits[0].i)
    best=-1;log=[];start=time.perf_counter()
    for epoch in range(3):
        net.train()
        if arch=='TGN':mem=torch.zeros_like(net.memory.memory);last=torch.zeros_like(net.memory.last_update)
        else:mem=last=None
        for batch in groups[0]:
            u,v,t,e=batch;ix=np.sort(rng.choice(len(u),min(32,len(u)),False));neg=negative(rng,pool,v[ix])
            pos=scores(net,arch,u[ix],v[ix],t[ix],mem);other=scores(net,arch,u[ix],neg,t[ix],mem)
            loss=(torch.nn.functional.softplus(-pos).mean()+torch.nn.functional.softplus(other).mean())/2;opt.zero_grad();loss.backward();opt.step()
            if arch=='TGN':mem,last=commit(net,mem.detach(),last.detach(),batch)
        result=training_eval(net,arch,groups[:2],pool,7822);log.append(dict(epoch=epoch+1,ap=result['ap'],auc=result['auc'],seconds=time.perf_counter()-start))
        if result['ap']>best:
            best=result['ap'];torch.save(net.state_dict(),checkpoint('uci',arch))
        print(arch,log[-1],flush=True)
    dump(ROOT/f'configs/training_{arch}.json',dict(seed=7821,epochs=log,sha256=sha(checkpoint('uci',arch))))
if __name__=='__main__':train(sys.argv[1])
