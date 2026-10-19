"""Structural check using deterministic joint masks, never used in selection."""
import json
import numpy as np
import torch
from engine import HERE,load,response_for,write_json,sha256

torch.set_num_threads(1)
root=HERE.parent/'runs/qiea_cross_model_v1'
checks=[]
with torch.no_grad():
    for backbone in ('tgat','tgn'):
        for dataset in ('wikipedia','reddit'):
            _,_,model,_,_=load(dataset,backbone)
            plan=json.loads((root/f'{backbone}_{dataset}/development_plan.json').read_text())
            for case in plan['cases'][:2]:
                r=response_for(model,case)
                for count in sorted(set([min(2,len(r.events)),case['qiea_budget']])):
                    deleted=r.events[:count]
                    r.base=r.lower(deleted)
                    r.deltas=torch.zeros((len(r.events),*r.base.shape))
                    mask=np.isin(r.events,deleted)[None]
                    predicted=float(r.predict(mask)[0])
                    native=r.native(deleted)
                    error=abs(predicted-native)
                    row={'cell':f'{backbone}_{dataset}','row_index':case['row_index'],'deleted':deleted.tolist(),'logit_error':error}
                    checks.append(row)
                    assert error<1e-5,row
    write_json(root/'joint_recomposition_check.json',{'status':'PASS','checks':checks,'script_sha256':sha256(__file__)})
    print('PASS',len(checks),max(r['logit_error'] for r in checks),flush=True)
