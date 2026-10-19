import json
import numpy as np
import torch
from engine import HERE,load,response_for,write_json

torch.set_num_threads(1)
root=HERE.parent/'runs/qiea_cross_model_v1'
checks=[]
with torch.no_grad():
    for backbone in ['tgat','tgn']:
        for dataset in ['wikipedia','reddit']:
            _,_,model,_,_=load(dataset,backbone)
            plan=json.loads((root/f'{backbone}_{dataset}/development_plan.json').read_text())
            for case in plan['cases']:
                r=response_for(model,case)
                r.base=r.lower(())
                f0=r.native(())
                fs=[]
                ds=[]
                for event in r.events:
                    fs.append(r.native([event]))
                    ds.append(r.lower([event])-r.base)
                r.deltas=torch.stack(ds)
                g0=float(r.predict(np.zeros((1,len(r.events)),bool))[0])
                gs=r.predict(np.eye(len(r.events),dtype=bool))
                error=max(abs(f0-g0),float(np.max(np.abs(np.array(fs)-gs))))
                row={'cell':f'{backbone}_{dataset}','row':case['row_index'],'identity_max_error':error}
                checks.append(row)
                write_json(root/'identity_smoke.json',checks)
                print(json.dumps(row),flush=True)
                assert error<1e-5,row
