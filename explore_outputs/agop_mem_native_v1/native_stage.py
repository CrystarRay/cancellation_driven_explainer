"""Run original attribution after the native training script finishes."""
import json
import pickle
import shutil
import time
import numpy as np
import torch
from native import HERE, Host, native_attribute, write, sha


def main():
    started=time.perf_counter()
    results=pickle.loads((HERE/'results/wikipedia_graph_sum_l1_gru_last_identity.pkl').read_bytes())
    assert 'test_ap' in results,'Wait for native training completion before freezing a model'
    best=int(np.argmax(results['val_aps']))
    source=HERE/f'saved_checkpoints/wikipedia_graph_sum_l1_gru_last_identity-{best}-link-prediction.pth'
    checkpoint=HERE/'frozen_model.pth'
    shutil.copyfile(source,checkpoint)
    write(HERE/'MODEL.json',{'checkpoint_sha256':sha(checkpoint),'best_epoch':best,
        'validation_ap':float(results['val_aps'][best]),'native_training_test_ap':float(results['test_ap']),
        'native_training_new_node_test_ap':float(results['new_node_test_ap']),
        'epochs_completed':len(results['val_aps']),'checkpoint_selection':'maximum validation AP',
        'training_config_sha256':sha(HERE/'train_config.json')})
    plan=json.loads((HERE/'CASES.json').read_text())
    h=Host(checkpoint,stop=plan['stop'])
    ds=({},{},{})
    replay_checks=[]
    dirty=None
    with torch.no_grad():
        for start in range(0,h.stop,100):
            batch=h.events.iloc[start:start+100]
            track=start>=plan['trace_start']
            # Compare the complete original update path at both an ordinary and
            # a traced batch; then restore the same starting state.
            if start in (100,plan['trace_start']+100):
                old=h.model.memory.backup_memory()
                reference_dicts=({},{},{}) if track else None
                h.batch(batch,reference_dicts)
                native=h.model.memory.backup_memory()
                h.model.memory.restore_memory(old)
                h.message_step(batch,ds if track else None,record_nodes=dirty if track else None)
                fast=h.model.memory.backup_memory()
                checks=[float((native[j]-fast[j]).abs().max()) for j in (0,1)]
                assert checks==[0.,0.],checks
                # Original aggregation touches every node in a defaultdict,
                # creating empty entries. Only nonempty queues affect execution.
                live_native={n for n,v in native[2].items() if v}
                live_fast={n for n,v in fast[2].items() if v}
                assert live_native==live_fast
                for node in live_native:
                    assert len(native[2][node])==len(fast[2][node])
                    for a,b in zip(native[2][node],fast[2][node]):
                        assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]) and a[2]==b[2]
                attribution_error=0.
                if track:
                    for node,times in reference_dicts[0].items():
                        for timestamp,record in times.items():
                            cached=ds[0][node][timestamp]
                            for key,value in record.items():
                                if torch.is_tensor(value):
                                    error=float((value-cached[key]).abs().max())
                                    attribution_error=max(attribution_error,error)
                                else:
                                    assert value==cached[key]
                    assert attribution_error<1e-8,attribution_error
                replay_checks.append({'start':start,'memory_error':checks[0],'last_update_error':checks[1],
                    'message_equality':True,'memoized_attribution_max_error':attribution_error})
                del reference_dicts,native,fast,old
            else:
                h.message_step(batch,ds if track else None,
                    record_nodes=dirty if track and start>plan['trace_start'] else None)
            dirty=set(map(int,np.r_[batch.u.to_numpy(),batch.i.to_numpy()]))
            if start%10000==0 or track:
                print(json.dumps({'stage':'warmup','row':start+100,'tracing':track,'seconds':time.perf_counter()-started}),flush=True)
        full=h.model.memory.backup_memory()
        memory,last=h.effective_memory()
        torch.save({'memory':memory,'last_update':last,'stored_state':full},HERE/'full_memory.pt')
        (HERE/'native').mkdir(exist_ok=True)
        # Match the official script: one target batch computes all topology
        # contributions, followed by per-target backtracking/decoder attribution.
        cases=plan['cases']
        h.model.forbidden_memory_update=True
        src=np.array([c['source'] for c in cases]);dst=np.array([c['destination'] for c in cases])
        outputs=h.model.compute_temporal_embeddings(src,dst,dst.copy(),
            np.array([c['timestamp'] for c in cases]),np.array([c['event'] for c in cases]),
            *ds,n_neighbors=10)
        for target_idx,case in enumerate(cases):
            begin=time.perf_counter()
            h.model.memory.restore_memory(full)
            z,scores,checks=native_attribute(h,case,ds,outputs,cases,target_idx)
            assert abs(checks['decoder_forward_error'])<1e-8,checks
            assert np.isfinite(list(scores.values())).all()
            assert all(0<e<=h.stop for e in scores)
            write(HERE/'native'/f"{case['id']}.json",{'case':case,'logit':z,'contributions':scores,
                  'checks':checks,'seconds':time.perf_counter()-begin})
            print(json.dumps({'stage':'native_attribution','id':case['id'],**checks,'seconds':time.perf_counter()-begin}),flush=True)
    write(HERE/'NATIVE_AUDIT.json',{'replay_checks':replay_checks,'seconds':time.perf_counter()-started,
        'native_attribution_body_sha256':sha(HERE/'original_attribution_body.py.txt'),
        'original_attribution_rules_unchanged':True})

if __name__=='__main__': main()
