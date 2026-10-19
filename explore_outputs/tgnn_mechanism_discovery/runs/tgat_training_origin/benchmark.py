"""Eight-update throughput/finite-gradient calibration only; no mechanism readouts."""
import sys,time,json
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT/'src'))
from sampling_cliff.data import load_config,load_dataset
from sampling_cliff.model import _load_qiea_classes,build_neighbor_finder
config=load_config(ROOT/'configs/wikipedia_full_panel.yaml');data=load_dataset(config,ROOT)
ngh,cls=_load_qiea_classes(ROOT/'vendor/qiea');train=data.events[data.events.ts<=data.events.ts.quantile(.7)]
finder=build_neighbor_finder(train,ngh);torch.set_num_threads(1);torch.manual_seed(101)
model=cls(finder,data.node_features,data.edge_features,device=torch.device('cuda:0'),num_layers=2,n_head=2,num_neighbors=10,drop_out=.1).cuda()
opt=torch.optim.Adam(model.parameters(),lr=.0001);rng=np.random.default_rng(101);pool=np.unique(train.i);elapsed=[]
for j in range(8):
    rows=train.iloc[rng.choice(len(train),512,replace=False)];fake=rng.choice(pool,512)
    torch.cuda.synchronize();start=time.monotonic();opt.zero_grad();p,n=model.contrast(rows.u.to_numpy(),rows.i.to_numpy(),fake,rows.ts.to_numpy())
    loss=torch.nn.functional.binary_cross_entropy(p,torch.ones_like(p))+torch.nn.functional.binary_cross_entropy(n,torch.zeros_like(n));loss.backward();opt.step();torch.cuda.synchronize();elapsed.append(time.monotonic()-start)
    assert torch.isfinite(loss)
print(json.dumps({'steps':8,'batch':512,'median_update_seconds':float(np.median(elapsed[2:])),'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'hardware':torch.cuda.get_device_name(),'claim':'throughput calibration only'},indent=2))
