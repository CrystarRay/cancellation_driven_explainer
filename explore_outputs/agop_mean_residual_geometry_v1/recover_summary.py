"""Recover only the failed JSON summary; keep all fitted matrices bit-identical."""
import json
import time

import numpy as np
import torch

from core import HERE, STOP, sha, write, load_host

started = time.perf_counter()
old_source = json.loads((HERE/'failed_summary_attempt/SOURCE_LOCK.json').read_text())
old_fit = json.loads((HERE/'failed_summary_attempt/FIT_LOCK.json').read_text())
changed_path = str(HERE/'prepare_fit.py')
for path,digest in old_source['files'].items():
    if path != changed_path:
        assert sha(path)==digest,path
for path,digest in old_fit['files'].items():
    assert sha(path)==digest,path
host,memory = load_host()
cases = json.loads((HERE/'CASES.json').read_text())['cases']
audit=[]
with torch.no_grad():
    for case in cases:
        node=case['anchor']
        fit=np.load(HERE/'fit'/f'{node}.npz')
        eigen=fit['eigenvalues']
        errors=[abs(float(host.logit({'source':node,'destination':partner,'timestamp':case['timestamp']},memory))
                    -fit['logits'][i]) for i,partner in enumerate(case['fit'][:3])]
        assert max(errors)<1e-10
        audit.append({'anchor':node,'mean_fallback':bool(np.linalg.norm(fit['mean'])<=1e-12),
            'batch_scalar_error':max(errors),'memory_norm':float(torch.linalg.vector_norm(memory[node])),
            'fit_gradient_norm':float(np.linalg.norm(fit['gradients'])),
            'fit_rank':int(np.sum(eigen>max(eigen[0]*1e-10,1e-20)))})
lines=(HERE/'failed_summary_attempt/prepare_fit.log').read_text().splitlines()
records=[json.loads(line) for line in lines if line.startswith('{')]
recovery_seconds=time.perf_counter()-started
write(HERE/'FIT_AUDIT.json',{'cases':audit,'native_replay_rows':STOP,
    'seconds':records[-1]['seconds']+recovery_seconds,'original_last_completed_stage_seconds':records[-1]['seconds'],
    'recovery_seconds':recovery_seconds,'max_rss_gib':None,
    'rss_note':'Original process peak was not saved after JSON failure; observed during run at 2.21 GiB, not a measured peak.',
    'recovered_summary_only':True,'all_fitted_files_unchanged':True})
source=dict(old_source)
source['files']=dict(old_source['files'])
source['files'][changed_path]=sha(changed_path)
source['engineering_amendment']='Explicit bool conversion in audit JSON only; old lock and failed source preserved.'
write(HERE/'SOURCE_LOCK.json',source)
fit_lock=dict(old_fit)
fit_lock['files']=dict(old_fit['files'])
fit_lock['files'][str(HERE/'SOURCE_LOCK.json')]=sha(HERE/'SOURCE_LOCK.json')
write(HERE/'FIT_LOCK.json',fit_lock)
write(HERE/'ENGINEERING_RECOVERY.json',{'reason':'NumPy boolean in audit JSON, after all fits and lock completed',
    'changed_source':changed_path,'old_sha256':old_source['files'][changed_path],'new_sha256':sha(changed_path),
    'fit_and_memory_checksums_unchanged':True,'all_cases_retained':True,
    'original_locks_and_log':'failed_summary_attempt/','recovery_seconds':recovery_seconds,
    'before_any_heldout_evaluation':not (HERE/'test').exists()})
print('Recovered audit for',len(cases),'nodes; all fit/memory checksums unchanged.')
