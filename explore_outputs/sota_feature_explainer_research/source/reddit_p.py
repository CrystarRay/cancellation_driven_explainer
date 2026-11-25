"""Reddit TGAT with unchanged native attention and cached unaffected recursive calls."""
from game_p import *
import os
QIEA=Path(os.environ.get('P_QIEA','/home/chenruizhang/.paseo/worktrees/operation-aware-results-clean/QIEA-TGX'))
sys.path.insert(0,str(QIEA))
from TGNNmodels.xgraph.models.ext.tgat.module import TGAN
from TGNNmodels.xgraph.models.ext.tgat.graph import NeighborFinder
MODEL=QIEA/'TGNNmodels/xgraph/models'
DATA=MODEL/'ext/tgat/processed'
@lru_cache(1)
def assets():
    df=pd.read_csv(DATA/'ml_reddit.csv');e=np.load(DATA/'ml_reddit.npy',mmap_mode='r');n=np.load(DATA/'ml_reddit_node.npy',mmap_mode='r')
    adj=[[] for _ in range(len(n))]
    for u,v,t,ix in df[['u','i','ts','e_idx']].itertuples(index=False,name=None):adj[u].append((v,ix,t));adj[v].append((u,ix,t))
    finder=NeighborFinder(adj,uniform=False)
    net=TGAN(finder,n,e,device='cpu',num_layers=2,n_head=2,num_neighbors=10,drop_out=0)
    net.load_state_dict(torch.load(MODEL/'checkpoints/tgat_reddit_best.pth',map_location='cpu',weights_only=True),strict=True)
    return net.float().eval().requires_grad_(False),df
def enrollment():
    net,df=assets();rows=[]
    for window in np.array_split(np.arange(int(.85*len(df)),len(df)),8):
        for i in window[len(window)//2:]:
            z=df.iloc[i];nodes=z[['u','i']].to_numpy(dtype=int);t=np.repeat(z.ts,2)
            _,es,_=net.ngh_finder.get_temporal_neighbor(nodes,t,10)
            choices=[a[a>0] for a in es]
            if all(len(v) for v in choices) and choices[0][-1]!=choices[1][-1]:
                rows.append(dict(query=int(z.e_idx),source=int(z.u),destination=int(z.i),time=float(z.ts),first=int(choices[0][-1]),second=int(choices[1][-1])))
                break
    assert len(rows)==8
    pd.DataFrame(rows).to_csv(ROOT/'tables/reddit_queries.csv',index=False)
    write('locks/reddit.json',dict(model=sha(MODEL/'checkpoints/tgat_reddit_best.pth'),queries=sha(ROOT/'tables/reddit_queries.csv'),config=sha(QIEA/'Xmethods/config/models/tgat.yaml'),data_index=sha(DATA/'ml_reddit.csv'),data_raw=sha(DATA/'ml_reddit.npy')))
class Tree:
    def __init__(self,net,n,t,l,events):
        self.n=len(n);self.l=l;self.net=net
        if not l:
            self.base=net.node_raw_embed[n];self.active=np.zeros(len(n),bool);return
        nb,ed,ts=net.ngh_finder.get_temporal_neighbor(n,t,10)
        self.src=Tree(net,n,t,l-1,events);self.child=Tree(net,nb.flatten(),ts.flatten(),l-1,events)
        self.mask=torch.tensor(nb==0);self.src_t=net.time_encoder(torch.zeros((len(n),1),dtype=torch.float32));self.t=net.time_encoder(torch.tensor(t[:,None]-ts).float())
        self.edges=net.edge_raw_embed[ed];self.map=torch.zeros(ed.shape,dtype=torch.long)
        for j,e in enumerate(events):self.map[ed==e]=j+1
        self.active=self.src.active|self.child.active.reshape(-1,10).any(1)|(self.map.numpy()>0).any(1);self.ix=np.where(self.active)[0]
        self.base=net.attn_model_list[l-1](self.src.base,self.src_t,self.child.base.reshape(-1,10,172),self.t,self.edges,self.mask)[0]
    def eval(self,delta):
        b=len(delta);out=self.base.expand(b,-1,-1)
        if not self.l or not len(self.ix):return out
        i=self.ix
        def grow(x):return x[i].expand(b,*x[i].shape).flatten(0,1)
        src=self.src.eval(delta)[:,i].flatten(0,1);ch=self.child.eval(delta).reshape(b,self.n,10,172)[:,i].flatten(0,1)
        edge=(self.edges[i]+delta[:,self.map[i]]).flatten(0,1)
        y=self.net.attn_model_list[self.l-1](src,grow(self.src_t),ch,grow(self.t),edge,grow(self.mask))[0]
        return out.index_copy(1,torch.tensor(i),y.reshape(b,len(i),172))
class RedditRows:
    def __init__(self,row):
        self.net,df=assets();self.q=row;self.query=int(row['query']);self.seed=0;self.events=(int(row['first']),int(row['second']))
        self.nodes=np.array([row['source'],row['destination']],int);self.times=np.repeat(float(row['time']),2)
        self.x=self.net.edge_raw_embed[list(self.events)].detach().flatten().double();raw=self.net.edge_raw_embed
        train=df.iloc[:int(.7*len(df))];fit=train.iloc[np.linspace(0,len(train)-1,36,dtype=int)].e_idx.values
        a=raw[fit].double();self.ref=a.mean(0).repeat(2)
        self.tree=Tree(self.net,self.nodes,self.times,2,self.events);self.native=self.original()
        self.cols=np.concatenate([172*i+np.random.default_rng([618920,e]).permutation(172)[:32] for i,e in enumerate(self.events)])
        self.references=np.tile(self.x.numpy(),(5,1))
        for j,w in enumerate([self.ref,a[0].repeat(2),a[-1].repeat(2),a[len(a)//2].repeat(2),self.ref*0]):self.references[j,self.cols]=w.numpy()[self.cols]
    def original(self):
        return float(self.net(self.nodes[:1],self.nodes[1:],self.times[:1])[0])
    def __call__(self,x):
        dx=(x-self.x).float().reshape(-1,2,172);z=self.tree.eval(torch.cat([dx[:,:1]*0,dx],1))
        return self.net.affinity_score(z[:,0],z[:,1]).flatten().double()
    def verify(self):
        rows=[]
        for state in (self.x,torch.tensor(self.references[0]),(self.x+torch.tensor(self.references[1]))/2):
            orig=self.net.edge_raw_embed[list(self.events)].clone()
            try:
                self.net.edge_raw_embed[list(self.events)]=state.float().reshape(2,172)
                native_y=self.original()
            finally:self.net.edge_raw_embed[list(self.events)]=orig
            cached=float(self(state[None])[0]);rows.append([native_y,cached,abs(native_y-cached)])
        u=torch.tensor(np.random.default_rng(self.query).normal(size=344));u/=u.norm()
        x=self.x.clone().requires_grad_(True);g=torch.autograd.grad(self(x[None]).sum(),x)[0]
        ep=.01;fd=float((self((x+ep*u)[None])-self((x-ep*u)[None])).detach()[0]/(2*ep));lin=float(g@u)
        assert max(r[-1] for r in rows)<1e-4 and abs(fd-lin)<.002,(rows,fd,lin)
        return dict(parity=rows,fd=fd,linear=lin,error=abs(fd-lin))
if __name__=='__main__':enrollment()
