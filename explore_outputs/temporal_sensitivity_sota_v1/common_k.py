"""Experiment K: immutable qualified Wikipedia model and exact fixed-context batching."""
from pathlib import Path
import sys,json,time,hashlib,os
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent
FROOT=ROOT.parent/'temporal_concept_encoding_utilization_v1'
GROOT=ROOT.parent/'temporal_motif_agop_v1'
sys.path.insert(0,str(FROOT/'source'))
from common import Dataset,build,load_weights,empty,replay_step,logits,gradient,parameter_hash,sha,write,ASSETS

def sync():
    if torch.cuda.is_available():torch.cuda.synchronize()
def tick():sync();return time.perf_counter()
def model(data,seed,step,device='cuda'):
    rec=next(x for x in json.loads((GROOT/'WIKIPEDIA_CHECKPOINT_MANIFEST.json').read_text()) if x['seed']==seed and x['step']==step)
    assert sha(rec['path'])==rec['sha256'];m=build(data,device,seed);load_weights(m,torch.load(rec['path'],map_location='cpu',weights_only=False)['weights']);m.eval()
    for p in m.parameters():p.requires_grad_(False)
    return m,rec

class Context:
    """Cache fixed historical tree; use original attention modules/weights, no approximation."""
    def __init__(self,m,memory,r,finder,arrays=None):
        self.m=m;self.r=r;dev=m.device
        if arrays is None:
            nodes2=np.array([r['source'],r['destination']]);times2=np.repeat(r['time'],2)
            nodes1,e2,t1=finder.get_temporal_neighbor(nodes2,times2,num_neighbors=10)
            nodes0,e1,t0=finder.get_temporal_neighbor(nodes1.ravel(),t1.ravel(),num_neighbors=10)
            arrays=dict(nodes2=nodes2,nodes1=nodes1.ravel(),nodes0=nodes0.ravel(),times2=times2,times1=t1.ravel(),times0=t0.ravel(),edges2=e2,edges1=e1)
            for l in [0,1,2]:arrays['base'+str(l)]=memory[arrays['nodes'+str(l)]].detach().cpu().numpy()
        self.arrays=arrays;self.x=torch.as_tensor(arrays['base2'],device=dev).reshape(1,344);self.base={};self.select={};self.static={}
        with torch.no_grad():
            for l in [0,1,2]:
                n=arrays['nodes'+str(l)];self.base[l]=torch.as_tensor(arrays['base'+str(l)],device=dev)+m.node_raw_features[n]
                self.select[l]=torch.as_tensor(np.stack([n==r['source'],n==r['destination']],1).astype(float),device=dev)
                if l:
                    times=arrays['times'+str(l)];child=arrays['times'+str(l-1)].reshape(-1,10);edge=arrays['edges'+str(l)]
                    self.static[l]=(m.time_encoder(torch.zeros((len(times),1),device=dev)),m.time_encoder(torch.as_tensor(times[:,None]-child,device=dev,dtype=torch.float64)),m.edge_raw_features[edge],torch.as_tensor(np.where(edge==0,-1e10,0),device=dev))
    def __call__(self,x):
        b=len(x);delta=(x-self.x).reshape(b,2,172);features={l:self.base[l][None]+torch.einsum('ns,bsd->bnd',self.select[l],delta) for l in [0,1,2]};z=features[0]
        for l,n in [(1,20),(2,2)]:
            st,nt,ef,mask=self.static[l]
            expand=lambda a:a[None].expand((b,)+a.shape).reshape((b*n,)+a.shape[1:])
            z,_=self.m.embedding_module.aggregate(l,features[l].reshape(b*n,172),expand(st),z.reshape(b*n,10,172),expand(nt),expand(ef),expand(mask))
            z=z.reshape(b,n,172)
        return self.m.affinity_score(z[:,0],z[:,1]).ravel()
    def value_gradient(self):
        x=self.x.detach().clone().requires_grad_(True);f=self(x);g=torch.autograd.grad(f.sum(),x)[0]
        return float(f.detach()),g.detach().cpu().numpy()[0]
    def responses(self,V,doses=(.001,.01,.1)):
        ds=np.array([s*e*v for e in doses for v in V for s in [1,-1]])
        with torch.no_grad():
            vals=[]
            for start in range(0,len(ds),16):vals.append(self(self.x+torch.as_tensor(ds[start:start+16],device=self.m.device)).cpu().numpy())
        return np.concatenate(vals).reshape(len(doses),len(V),2)

def eig(M):
    e,u=np.linalg.eigh((M+M.T)/2);return np.maximum(e[::-1],0),u[:,::-1]
