import json
import resource
import time

import numpy as np
import torch

from core import HERE, SEED, bind, write, load_host, gradients, logits, verify_lock, check_runtime


def main():
    started = time.perf_counter()
    verify_lock('SOURCE_LOCK.json')
    verify_lock('FIT_LOCK.json')
    cases = json.loads((HERE/'CASES.json').read_text())['cases']
    host, memory = load_host()
    (HERE/'test').mkdir(exist_ok=True)
    (HERE/'responses').mkdir(exist_ok=True)
    fd_checks, zero_checks = [], []
    for case in cases:
        node = case['anchor']
        fitted = np.load(HERE/'fit'/f'{node}.npz')
        z0, gs = gradients(host, memory, case, case['test'])
        np.savez_compressed(HERE/'test'/f'{node}.npz',logits=z0,gradients=gs)
        norm = max(float(torch.linalg.vector_norm(memory[node])),1.)
        names = ['mean1','agop1','agop8','residual7','diagonal8'] + [f'random7_{i}' for i in range(4)]
        directions = np.concatenate([fitted[name].T for name in names], axis=0)
        labels = [name for name in names for _ in range(fitted[name].shape[1])]
        response = np.empty((2,len(directions),2,len(case['test'])))
        with torch.no_grad():
            zero = logits(host,bind(memory,node,memory[node]),node,case['test'],case['timestamp']).numpy()
            zero_error = float(np.max(np.abs(zero-z0)))
            assert zero_error == 0.
            zero_checks.append({'anchor':node,'error':zero_error})
            for amplitude_id, relative in enumerate([.001,.01]):
                eps = relative*norm
                for direction_id, direction in enumerate(directions):
                    for sign_id, sign in enumerate([-1,1]):
                        changed = bind(memory,node,memory[node]+sign*eps*torch.from_numpy(direction))
                        response[amplitude_id,direction_id,sign_id] = logits(
                            host,changed,node,case['test'],case['timestamp']).numpy()-z0
                check_runtime(started)
            rng = np.random.default_rng(SEED+1000000+node)
            for direction_id in range(3):
                direction = rng.normal(size=172)
                direction /= np.linalg.norm(direction)
                ad = gs[:3]@direction
                finite = []
                for relative in [1e-5,3e-6]:
                    eps = relative*norm
                    plus = logits(host,bind(memory,node,memory[node]+eps*torch.from_numpy(direction)),
                                  node,case['test'][:3],case['timestamp']).numpy()
                    minus = logits(host,bind(memory,node,memory[node]-eps*torch.from_numpy(direction)),
                                   node,case['test'][:3],case['timestamp']).numpy()
                    finite.append((plus-minus)/(2*eps))
                for partner_id in range(3):
                    values = np.array([ad[partner_id],finite[0][partner_id],finite[1][partner_id]])
                    error = float(values.max()-values.min())
                    tolerance = float(1e-7+.005*np.max(np.abs(values)))
                    fd_checks.append({'anchor':node,'direction':direction_id,'partner':case['test'][partner_id],
                                      'autograd':float(values[0]),'finite1':float(values[1]),'finite2':float(values[2]),
                                      'error':error,'tolerance':tolerance,'pass':error<=tolerance})
        assert np.isfinite(response).all() and np.isfinite(gs).all()
        np.savez_compressed(HERE/'responses'/f'{node}.npz',directions=directions,labels=np.asarray(labels),
                            changes=response,relative_amplitudes=[.001,.01],memory_scale=norm,baseline_logits=z0)
        print(json.dumps({'stage':'heldout_and_response','anchor':node,
                          'seconds':time.perf_counter()-started}),flush=True)
    write(HERE/'EVALUATION_AUDIT.json',{'finite_differences':fd_checks,
          'fd_passed':sum(c['pass'] for c in fd_checks),'fd_total':len(fd_checks),'zero_checks':zero_checks,
          'logical_perturbed_queries':20*2*53*2*64,'all_finite':True,
          'seconds':time.perf_counter()-started,'max_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})


if __name__ == '__main__':
    main()
