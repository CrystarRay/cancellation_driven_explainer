"""Independently recompute reported traces and intervention energies from caches."""
import json
import platform
import sys

import numpy as np
import pandas as pd
import torch

from core import HERE, PARENT, STOP, sha, write, verify_lock


def main():
    source = verify_lock('SOURCE_LOCK.json')
    fit_lock = verify_lock('FIT_LOCK.json')
    cases = json.loads((HERE/'CASES.json').read_text())
    events = pd.read_csv(PARENT/'data/ml_wikipedia.csv').iloc[:STOP]
    cap = pd.read_csv(HERE/'capture_table.csv').set_index(['anchor','method'])
    response = pd.read_csv(HERE/'response_table.csv').set_index(['anchor','method','relative_amplitude'])
    old_lock = json.loads((HERE/'failed_summary_attempt/FIT_LOCK.json').read_text())
    protected = [path for path in old_lock['files'] if path.endswith('.npz') or path.endswith('memory.pt')]
    assert all(sha(path)==old_lock['files'][path] for path in protected)
    capture_errors, response_errors, orthogonal_errors = [],[],[]
    query_counts = 0
    for case in cases['cases']:
        node=case['anchor']
        assert node not in cases['excluded']
        assert node in set(events.iloc[-2000:].u)
        historical = set(events.loc[events.u==node,'i'])
        assert len(historical)>=8 and len(historical)==case['past_degree']
        assert len(case['fit'])==len(case['test'])==64
        assert not set(case['fit']) & set(case['test'])
        assert len(set(case['fit'])&historical)==len(set(case['test'])&historical)==case['known_per_split']
        assert events.ts.max()<case['timestamp']
        fit=np.load(HERE/'fit'/f'{node}.npz')
        test=np.load(HERE/'test'/f'{node}.npz')
        raw=np.load(HERE/'responses'/f'{node}.npz')
        heldout_matrix=test['gradients'].T@test['gradients']/64
        assert np.max(np.abs(fit['agop']-fit['gradients'].T@fit['gradients']/64))<1e-12
        bases={name:fit[name] for name in ['mean1','agop1','agop8','residual7','diagonal8']}
        bases['mean_residual8']=np.column_stack([fit['mean1'],fit['residual7']])
        for name,basis in bases.items():
            orthogonal_errors.append(float(np.max(np.abs(basis.T@basis-np.eye(basis.shape[1])))))
            expected=float(np.trace(basis.T@heldout_matrix@basis)/np.trace(heldout_matrix))
            capture_errors.append(abs(expected-cap.loc[(node,name),'heldout_capture']))
        random_capture=[]
        for j in range(4):
            basis=fit[f'random7_{j}']
            random_capture.append(float(np.trace(basis.T@heldout_matrix@basis)/np.trace(heldout_matrix)))
            orthogonal_errors.extend([float(np.max(np.abs(basis.T@basis-np.eye(7)))),
                                      float(np.max(np.abs(fit['mean1'].T@basis)))])
        capture_errors.extend([abs(np.mean(random_capture)-cap.loc[(node,'random7'),'heldout_capture']),
            abs(np.mean(random_capture)+cap.loc[(node,'mean1'),'heldout_capture']-cap.loc[(node,'mean_random8'),'heldout_capture'])])
        orthogonal_errors.append(float(np.max(np.abs(fit['mean1'].T@fit['residual7']))))
        # Recompute raw energies without using report.py's union-index construction.
        for ai,amplitude in enumerate(raw['relative_amplitudes']):
            energy_by_name={}
            for name in np.unique(raw['labels']):
                values=raw['changes'][ai,raw['labels']==name]
                energy_by_name[name]=float(np.mean(values**2)/(amplitude*raw['memory_scale'])**2)
            energy_by_name['random7']=np.mean([energy_by_name[f'random7_{j}'] for j in range(4)])
            energy_by_name['mean_residual8']=(energy_by_name['mean1']+7*energy_by_name['residual7'])/8
            energy_by_name['mean_random8']=(energy_by_name['mean1']+7*energy_by_name['random7'])/8
            for name in cap.loc[node].index:
                response_errors.append(abs(energy_by_name[name]-response.loc[(node,name,amplitude),'actual_energy']))
        assert raw['changes'].shape==(2,53,2,64)
        query_counts+=raw['changes'].size
    assert max(capture_errors)<1e-10
    assert max(response_errors)<1e-12
    assert max(orthogonal_errors)<1e-10
    original=json.loads((HERE/'FINAL_AUDIT.json').read_text())
    original.update({'independent_trace_checks':len(capture_errors),'max_capture_recompute_error':max(capture_errors),
        'independent_response_checks':len(response_errors),'max_response_recompute_error':max(response_errors),
        'max_orthogonality_error':max(orthogonal_errors),'structural_selection_and_disjoint_queries_verified':True,
        'logical_perturbed_queries_independently_counted':query_counts,
        'recovered_fit_and_memory_artifacts_unchanged':len(protected),'source_files_checked':len(source['files']),
        'fit_locked_files_checked':len(fit_lock['files'])})
    write(HERE/'FINAL_AUDIT.json',original)
    write(HERE/'RUN_RECORD.json',{'python':sys.version,'pytorch':torch.__version__,'numpy':np.__version__,
        'platform':platform.platform(),'device':'cpu','threads':1,'dtype':'float64',
        'commands':['prepare_fit.py (all fits completed; audit JSON failed)',
                    'recover_summary.py (explicit bool conversion; caches unchanged)',
                    'evaluate.py','report.py','audit.py'],
        'environment':{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'},
        'scientific_protocol_unchanged':True,'no_heldout_outcome_tuning':True})
    # Run without redirecting stdout into a hashed file.
    files={str(path.relative_to(HERE)):sha(path) for path in sorted(HERE.rglob('*'))
           if path.is_file() and path.name!='MANIFEST.json' and '__pycache__' not in path.parts}
    write(HERE/'MANIFEST.json',{'files':files,'includes_completed_logs':True})
    print(json.dumps(original,indent=2))


if __name__=='__main__':
    main()
