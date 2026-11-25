"""Native historical query hosts. Compact replay records GRU inputs at every commit."""
from models import *
from functools import lru_cache
from contextlib import nullcontext
from saturated import native_mask_gradient
sys.path.insert(0,str(EXP/'project_p6_retained_state_search/source'))
import common6 as rel
from search6 import solve,Policy
from reddit_p import Tree
def read(p):return json.loads(p.read_text())
class AttentionTree(Tree):
    # Same TGAT recursion and attention modules as the released 172-channel adapter,
    # with the feature dimension inferred from the host for CollegeMsg.
    def __init__(self,net,n,t,l,events):
        self.n=len(n);self.l=l;self.net=net;self.dim=net.feat_dim
        if not l:
            self.base=net.node_raw_embed[n];self.active=np.zeros(len(n),bool);return
        nb,ed,ts=net.ngh_finder.get_temporal_neighbor(n,t,10)
        self.src=AttentionTree(net,n,t,l-1,events);self.child=AttentionTree(net,nb.flatten(),ts.flatten(),l-1,events)
        self.mask=torch.tensor(nb==0);self.src_t=net.time_encoder(torch.zeros((len(n),1),dtype=torch.float32));self.t=net.time_encoder(torch.tensor(t[:,None]-ts).float())
        self.edges=net.edge_raw_embed[ed];self.map=torch.zeros(ed.shape,dtype=torch.long)
        for j,e in enumerate(events):self.map[ed==e]=j+1
        self.active=self.src.active|self.child.active.reshape(-1,10).any(1)|(self.map.numpy()>0).any(1);self.ix=np.flatnonzero(self.active)
        self.base=net.attn_model_list[l-1](self.src.base,self.src_t,self.child.base.reshape(-1,10,self.dim),self.t,self.edges,self.mask)[0]
    def eval(self,dx):
        b=len(dx);out=self.base.expand(b,-1,-1)
        if not self.l or not len(self.ix):return out
        i=self.ix
        def grow(x):return x[i].expand(b,*x[i].shape).flatten(0,1)
        src=self.src.eval(dx)[:,i].flatten(0,1);ch=self.child.eval(dx).reshape(b,self.n,10,self.dim)[:,i].flatten(0,1)
        edge=(self.edges[i]+dx[:,self.map[i]]).flatten(0,1)
        y=self.net.attn_model_list[self.l-1](src,grow(self.src_t),ch,grow(self.t),edge,grow(self.mask))[0]
        return out.index_copy(1,torch.tensor(i),y.reshape(b,len(i),self.dim))
class TGATRows:
    def __init__(self,host,r,ev):
        self.net=host.net;self.events=ev;self.query=r['query'];self.seed=host.seed
        self.nodes=np.array([r['source'],r['destination']]);self.times=np.full(2,r['time'],float)
        self.x=self.net.edge_raw_embed[ev].flatten().double();self.tree=AttentionTree(self.net,self.nodes,self.times,2,ev)
        self.native=self.original(self.x)
    def original(self,x):
        with torch.no_grad():
            data=self.net.edge_raw_embed;before=data[self.events].clone()
            try:
                data[self.events]=x.reshape_as(before).to(data);return float(self.net(self.nodes[:1],self.nodes[1:],self.times[:1]).item())
            finally:data[self.events]=before
    def __call__(self,x):
        dx=(x-self.x).float().reshape(len(x),len(self.events),-1);z=self.tree.eval(torch.cat([dx[:,:1]*0,dx],1))
        return self.net.affinity_score(z[:,0],z[:,1]).reshape(-1).double()+0*x[:,0]
class Corpus:
    def __init__(self,net,df):
        self.groups=sum([batches(z) for z in parts(df)],[]);self.net=net
        records=[update_info(g) for g in self.groups];self.offset=np.r_[1,1+np.cumsum([len(z[0]) for z in records])]
        self.batchmap=np.zeros(len(df)+1,int);h=np.zeros(net.n_nodes,np.int32);last=torch.zeros_like(net.memory.last_update)
        self.heads=np.empty((len(self.groups)+1,len(h)),np.int32);self.heads[0]=h
        self.states=torch.zeros((int(self.offset[-1]),net.n_node_features),dtype=net.edge_raw_features.dtype)
        self.parent=[];self.partner=[];self.gaps=[];self.edges=[]
        with torch.no_grad():
            for j,(nodes,peer,t,e) in enumerate(records):
                a,b=self.offset[j:j+2];self.batchmap[self.groups[j][-1]]=j
                ix=h[nodes].copy();ip=h[peer].copy();tt=torch.tensor(t,dtype=last.dtype);gap=tt-last[nodes]
                te=net.time_encoder(gap[:,None])[:,0];hidden=self.states[ix]
                self.states[a:b]=net.memory_updater.memory_updater(torch.cat([hidden,self.states[ip],net.edge_raw_features[e],te],1),hidden)
                self.parent.append(ix);self.partner.append(ip);self.edges.append(e);self.gaps.append(gap)
                h[nodes]=np.arange(a,b);self.heads[j+1]=h;last[nodes]=tt
    def memory(self,j):return self.states[self.heads[j]]
class MemoryRows:
    def __init__(self,host,r,ev):
        net=self.net=host.net;cc=self.cc=host.cc;self.events=ev;self.query=r['query'];self.seed=host.seed;self.r=r;self.host=host
        self.batch=int(cc.batchmap[self.query]);self.start=min(self.batch,int(cc.batchmap[ev].min()))
        self.x=net.edge_raw_features[ev].flatten().detach().double();self.dim=net.n_node_features
        nodes=np.array([r['source'],r['destination']]+([0] if host.ds=='reddit' else []));ts=np.full(len(nodes),r['time'],float)
        levels=[]
        for n in [2,1]:
            nb,ed,nt=host.nd.get_temporal_neighbor(nodes,ts,10);levels.append((nodes,ts,ed,nt))
            nodes,ts=nb.ravel(),nt.ravel()
        heads=cc.heads[self.batch];need=np.zeros(cc.offset[self.batch],bool);need[heads[nodes]]=True
        for ns,_,_,_ in levels:need[heads[ns]]=True
        needed={}
        for j in range(self.batch-1,self.start-1,-1):
            a,b=cc.offset[j:j+2];ix=np.flatnonzero(need[a:b]);needed[j]=ix;need[cc.parent[j][ix]]=True;need[cc.partner[j][ix]]=True
        edit=np.zeros(len(host.df)+1,int);edit[ev]=np.arange(1,len(ev)+1);active=np.zeros(len(need),np.int32);count=0;self.blocks=[]
        for j in range(self.start,self.batch):
            ix=needed[j];ih=cc.parent[j][ix];ip=cc.partner[j][ix];ee=cc.edges[j][ix]
            changed=(active[ih]!=0)|(active[ip]!=0)|(edit[ee]!=0);sel=ix[changed]
            if not len(sel):continue
            ih,ip,ee=ih[changed],ip[changed],ee[changed];ids=cc.offset[j]+sel
            self.blocks.append((active[ih].copy(),active[ip].copy(),edit[ee],cc.states[ih],cc.states[ip],cc.states[ids],net.time_encoder(cc.gaps[j][sel,None])[:,0],net.edge_raw_features[ee]))
            active[ids]=np.arange(count+1,count+len(sel)+1);count+=len(sel)
        self.base=cc.states[heads[nodes]]+net.node_raw_features[nodes];self.sink=active[heads[nodes]];self.levels=[]
        for ns,ts,ed,nt in reversed(levels):
            dt=torch.tensor(ts[:,None]-nt,dtype=self.base.dtype)
            self.levels.append((cc.states[heads[ns]]+net.node_raw_features[ns],active[heads[ns]],net.time_encoder(dt*0)[:,:1],net.time_encoder(dt),net.edge_raw_features[ed],edit[ed],torch.tensor(np.where(ed==0,-1e10,0),dtype=self.base.dtype)))
        self.native=host.score(r)
    def __call__(self,x):
        b=len(x);D=self.dim;dx=(x-self.x).to(self.base).reshape(b,-1,D);zero=dx.new_zeros(b,1,D);dx=torch.cat([zero,dx],1);bank=zero
        for ih,ip,ie,h,p,post,te,ef in self.blocks:
            own=h+bank[:,ih];peer=p+bank[:,ip];raw=torch.cat([own,peer,ef+dx[:,ie],te.expand_as(own)],2)
            new=self.net.memory_updater.memory_updater(raw.flatten(0,1),own.flatten(0,1)).reshape_as(own)-post
            bank=torch.cat([bank,new],1)
        z=self.base+bank[:,self.sink]
        for l,(base,idx,st,nt,ef,ei,mask) in enumerate(self.levels,1):
            def expand(t):return t.expand(b,*t.shape).flatten(0,1)
            h=(base+bank[:,idx]).flatten(0,1)
            with native_mask_gradient(self.net.embedding_module.attention_models[l-1]) if self.host.ds=="reddit" and x.requires_grad else nullcontext():
                z=self.net.embedding_module.aggregate(l,h,expand(st),z.reshape(-1,10,D),expand(nt),(ef+dx[:,ei]).flatten(0,1),expand(mask))[0].reshape(b,-1,D)
        return self.net.affinity_score(z[:,0],z[:,1]).reshape(-1).double()+x[:,0]*0
    def original(self,x):
        # Direct module readout and chronological replay from the identical prefix before any edited event.
        net=self.net;cc=self.cc;w=net.edge_raw_features;orig=w[self.events].clone();head=cc.heads[self.start]
        with torch.no_grad():
            try:
                w[self.events]=x.reshape_as(orig).to(w);mem=cc.memory(self.start)
                last=torch.zeros_like(net.memory.last_update)
                for j in range(self.start):
                    nodes,peer,t,e=update_info(cc.groups[j]);last[nodes]=torch.as_tensor(t,dtype=last.dtype)
                for j in range(self.start,self.batch):mem,last=commit(net,mem,last,cc.groups[j])
                return self.host.score(self.r,mem=mem)
            finally:w[self.events]=orig
class Host:
    def __init__(self,ds,arch,seed):
        self.ds=ds;self.arch=arch;self.seed=seed;t=time.perf_counter();self.df,self.raw,n=load(ds)
        if ds=='wiki' and arch=='TGN':
            self.native=rel.p.native;self.native.queries=rel.p.wiki_index;self.net=self.native.net_record(seed)[0];self.nd=self.native.finder();self.index=rel.p.wiki_index();self.native.states(seed)
        else:
            self.nd=finder(self.df,len(n));self.net=make(ds,arch,self.df,self.raw,n,self.nd)
            self.net.load_state_dict(torch.load(checkpoint(ds,arch),weights_only=True,map_location='cpu'),strict=True);self.net.eval().requires_grad_(False)
            if arch=='TGN':self.cc=Corpus(self.net,self.df)
        self.prep=time.perf_counter()-t
    def score(self,r,dst=None,mem=None):
        u=np.array([r['source']]);v=np.array([r['destination'] if dst is None else dst]);t=np.array([r['time']],float)
        with torch.no_grad():
            if self.arch=='TGN' and self.ds=='wiki':
                j=int(self.index.loc[r['query'],'batch']);mem=torch.tensor(self.native.states(self.seed)[self.native.schedule()[-1][j]])
                self.net.set_neighbor_finder(self.nd);return float(self.native.m3.logits(self.net,mem,u,v,t).item())
            if self.arch=='TGN' and mem is None:mem=self.cc.memory(self.cc.batchmap[r['query']])
            return float(scores(self.net,self.arch,u,v,t,mem,self.ds=='reddit' and self.arch=='TGN').item())
    def rows(self,r,ev):
        if self.arch=='TGAT':return TGATRows(self,r,ev)
        if self.ds=='wiki':return self.native.get_context(self.seed,r['query'],tuple(ev))
        return MemoryRows(self,r,ev)
def game(host,r,d):
    cols=np.array(r['pools'][str(d)]);dim=host.raw.shape[1];ev=r['events'][:1+cols.max()//dim];fn=host.rows(r,ev);raw=host.raw
    vals=np.vstack([raw[r['fit_ids']].mean(0,dtype=float),raw[r['fit']]])
    x=fn.x.numpy();refs=np.tile(x,(25,1));refs[:,cols]=vals[:,cols%dim];fn.ref=torch.tensor(refs[0])
    g=rel.p.Game(fn,cols,refs);g.ids=[-1,*r['fit']];g.rec=dict(r);
    if host.ds=='wiki' and host.arch=='TGN':g.rec['batch']=int(host.index.loc[r['query'],'batch'])
    return g
