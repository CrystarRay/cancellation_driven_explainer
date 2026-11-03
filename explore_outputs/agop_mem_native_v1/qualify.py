import json
import time
import numpy as np
import torch
from native import HERE, Host, native_attribute, write


def main():
    # Smoke cases precede training/validation/test query selection and are never
    # used in the comparison. Random weights qualify implementation only.
    h = Host(stop=1000)
    dicts = ({},{},{})
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, 1000, 100):
            h.batch(h.events.iloc[start:start+100], dicts)
        full = h.model.memory.backup_memory()
        rows = []
        for i in (1000,1001,1002):
            h.model.memory.restore_memory(full)
            r = h.events.iloc[i]
            c = dict(source=int(r.u), destination=int(r.i), timestamp=float(r.ts), event=int(r['idx']))
            z0 = float(h.logit(c))
            z, scores, check = native_attribute(h,c,dicts)
            check.update(event=c['event'],native_logit=z0,attribution_logit=z)
            rows.append(check)
    result = {'cases':rows,'seconds':time.perf_counter()-started,
              'source_modified':False,'weight_status':'random smoke only'}
    write(HERE/'NATIVE_QUALIFICATION.json', result)
    print(json.dumps(result),flush=True)
    assert max(abs(x['decoder_forward_error']) for x in rows)<1e-8
    assert max(abs(x['logit_conservation_error']) for x in rows)<1e-4

if __name__=='__main__': main()
