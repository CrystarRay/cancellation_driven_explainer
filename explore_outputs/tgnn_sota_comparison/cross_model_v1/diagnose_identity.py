import json
import torch
import numpy as np
from engine import load,response_for,HERE

torch.set_num_threads(1)
for backbone in ['tgat','tgn']:
    plan=json.loads((HERE.parent/f'runs/qiea_cross_model_v1/{backbone}_reddit/development_plan.json').read_text())
    _,_,model,_,_=load('reddit',backbone)
    with torch.no_grad():
        r=response_for(model,plan['cases'][0])
        r.base=r.lower(())
        r.deltas=torch.zeros((len(r.events),*r.base.shape))
        print(backbone,'full native',r.native(()),'surrogate',r.predict(np.zeros((1,len(r.events)),bool)),flush=True)
        print('timestamp',r.timestamp,'rootdtype',r.root_times.dtype,'nghdtype',r.neighbors(())[2].dtype,flush=True)
