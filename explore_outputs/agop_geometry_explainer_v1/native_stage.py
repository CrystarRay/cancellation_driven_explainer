import gc
import json
import resource
import time
import numpy as np
import torch
from core import HERE,PARENT,Host,native_attribute,write,verify


def compare_state(a,b):
    errors=[float((a[i]-b[i]).abs().max()) for i in (0,1)]
    assert errors==[0.,0.],errors
    left={n for n,v in a[2].items() if v};right={n for n,v in b[2].items() if v}
    assert left==right
    for node in left:
        assert len(a[2][node])==len(b[2][node])
        for x,y in zip(a[2][node],b[2][node]):
            assert torch.equal(x[0],y[0]) and torch.equal(x[1],y[1]) and x[2]==y[2]
    return errors


def main():
    verify('SOURCE_LOCK.json')
    groups=json.loads((HERE/'CASES.json').read_text())['groups']
    candidates=json.loads((HERE/'CANDIDATES.json').read_text())['cases']
    checks=[];timings=[];started=time.perf_counter()
    for group in groups:
        begin=time.perf_counter();stop=group['stop'];trace_start=stop-2000
        h=Host(PARENT/'frozen_model.pth',stop=stop);ds=({},{},{});dirty=None
        with torch.no_grad():
            for start in range(0,stop,100):
                batch=h.events.iloc[start:start+100];track=start>=trace_start
                if start in (100,trace_start+100):
                    old=h.model.memory.backup_memory();reference=({},{},{}) if track else None
                    h.batch(batch,reference);native=h.model.memory.backup_memory()
                    h.model.memory.restore_memory(old)
                    h.message_step(batch,ds if track else None,record_nodes=dirty if track else None)
                    fast=h.model.memory.backup_memory();errors=compare_state(native,fast);attr_error=0.
                    if track:
                        for node,times in reference[0].items():
                            for timestamp,record in times.items():
                                cached=ds[0][node][timestamp]
                                for key,value in record.items():
                                    if torch.is_tensor(value):attr_error=max(attr_error,float((value-cached[key]).abs().max()))
                                    else:assert value==cached[key]
                        assert attr_error<1e-8
                    checks.append({'stop':stop,'batch':start,'memory_error':errors[0],
                                   'last_update_error':errors[1],'messages_equal':True,'attribution_error':attr_error})
                    del old,native,fast,reference
                else:
                    h.message_step(batch,ds if track else None,
                        record_nodes=dirty if track and start>trace_start else None)
                dirty=set(map(int,np.r_[batch.u.to_numpy(),batch.i.to_numpy()]))
                if (start+100)%20000==0 or start==trace_start:
                    print(json.dumps({'stage':'native_warmup','stop':stop,'row':start+100,
                                      'seconds':time.perf_counter()-started}),flush=True)
            full=h.model.memory.backup_memory();memory,last=h.effective_memory()
            torch.save(memory,HERE/'states'/f'{stop}.pt')
            cases=group['cases'];h.model.forbidden_memory_update=True
            src=np.array([c['source'] for c in cases]);dst=np.array([c['destination'] for c in cases])
            outputs=h.model.compute_temporal_embeddings(src,dst,dst.copy(),np.array([c['timestamp'] for c in cases]),
                        np.array([c['event'] for c in cases]),*ds,n_neighbors=10)
            for index,case in enumerate(cases):
                one=time.perf_counter();h.model.memory.restore_memory(full)
                z,scores,audit=native_attribute(h,case,ds,outputs,cases,index)
                assert abs(audit['decoder_forward_error'])<1e-8,audit
                assert np.isfinite(list(scores.values())).all()
                assert sorted(scores)==candidates[case['id']],case['id']
                write(HERE/'native'/f"{case['id']}.json",{'case':case,'logit':z,'contributions':scores,
                     'checks':audit,'seconds':time.perf_counter()-one,'structural_candidates_match':True})
                print(json.dumps({'stage':'native_attribution','case':case['id'],'candidates':len(scores),
                                  'seconds':time.perf_counter()-started}),flush=True)
        timings.append({'stop':stop,'seconds':time.perf_counter()-begin})
        del h,ds,full,memory,last,outputs
        gc.collect()
    write(HERE/'NATIVE_AUDIT.json',{'replay_checks':checks,'groups':timings,'seconds':time.perf_counter()-started,
          'max_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
          'candidate_matches':60,'original_attribution_rules_unchanged':True})


if __name__=='__main__':main()
