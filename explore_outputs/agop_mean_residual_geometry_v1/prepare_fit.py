import json
import resource
import time

import numpy as np
import pandas as pd
import torch

from core import HERE, PARENT, SOURCE, SEED, STOP, Host, sha, write, logits, gradients, geometry, check_runtime


def main():
    started = time.perf_counter()
    events = pd.read_csv(PARENT / 'data/ml_wikipedia.csv')
    past = events.iloc[:STOP]
    previous = json.loads((PARENT / 'CASES.json').read_text())
    excluded = {c['source'] for c in previous['cases']} | {8802,4086,41,9169,8348}
    neighbours = past.groupby('u')['i'].apply(lambda x: sorted(set(x)))
    active = set(past.iloc[-2000:].u) - excluded
    eligible = sorted(x for x in active if len(neighbours.loc[x]) >= 8)
    rng = np.random.default_rng(SEED)
    anchors = rng.choice(eligible, 20, replace=False)
    universe = set(past.i)
    timestamp = float(past.iloc[-1].ts) + 1
    cases = []
    for node in anchors:
        known = rng.permutation(neighbours.loc[node])
        unknown = rng.permutation(sorted(universe - set(known)))
        k = min(16, len(known)//2)
        fit = np.r_[known[:k], unknown[:64-k]].astype(int).tolist()
        test = np.r_[known[k:2*k], unknown[64-k:2*(64-k)]].astype(int).tolist()
        assert len(fit) == len(test) == 64 and not set(fit) & set(test)
        cases.append({'anchor': int(node), 'timestamp': timestamp, 'past_degree': len(known),
                      'known_per_split': k, 'fit': fit, 'test': test})
    write(HERE / 'CASES.json', {'seed': SEED, 'stop': STOP, 'excluded': sorted(excluded),
          'eligible_count': len(eligible), 'cases': cases})
    prior_lock = json.loads((PARENT / 'SOURCE_LOCK.json').read_text())
    files = {str(SOURCE / name): digest for name, digest in prior_lock['files'].items()}
    for path in list(HERE.glob('*.py')) + list(HERE.glob('*.md')) + [HERE/'CASES.json',
            PARENT/'frozen_model.pth', PARENT/'native.py', PARENT/'MANIFEST.json']:
        files[str(path)] = sha(path)
    for path in (PARENT/'data').glob('*.npy'):
        files[str(path)] = sha(path)
    files[str(PARENT/'data/ml_wikipedia.csv')] = sha(PARENT/'data/ml_wikipedia.csv')
    for path in (PARENT/'fits').glob('*'):
        files[str(path)] = sha(path)
    for path, digest in files.items():
        assert sha(path) == digest, path
    write(HERE/'SOURCE_LOCK.json', {'files':files, 'protocol_sha256':sha(HERE/'PROTOCOL.md')})

    # Descriptive reuse of old context-averaged gradients, separate from new test.
    cache_rows = []
    for path in sorted((PARENT/'fits').glob('*.npz')):
        g = np.load(path)['gradients']
        mu = g.mean(axis=0)
        trace = float(np.mean(np.sum(g*g, axis=1)))
        u = mu / max(np.linalg.norm(mu), 1e-300)
        outside = float(np.mean(np.sum((g - (g@u)[:, None]*u)**2, axis=1)))
        eigen = np.linalg.eigvalsh(g@g.T/len(g)).clip(0)
        cache_rows.append({'case':path.stem, 'trace':trace,
                           'mean_outer_fraction':float(mu@mu/trace) if trace else None,
                           'mean_orthogonal_fraction':outside/trace if trace else None,
                           'top1_fraction':float(eigen[-1]/trace) if trace else None})
    write(HERE/'EXISTING_CACHE_DIAGNOSTIC.json', {'scope':'exploratory context-averaged geometry', 'cases':cache_rows})

    host = Host(PARENT/'frozen_model.pth', stop=STOP)
    with torch.no_grad():
        for begin in range(0, STOP, 100):
            host.batch(past.iloc[begin:begin+100])
            if (begin+100) % 20000 == 0:
                print(json.dumps({'stage':'native_replay','rows':begin+100,
                                  'seconds':time.perf_counter()-started}), flush=True)
            check_runtime(started)
        memory = host.effective_memory()[0].detach().clone()
    assert memory.dtype == torch.float64 and torch.isfinite(memory).all()
    torch.save(memory, HERE/'memory.pt')
    (HERE/'fit').mkdir(exist_ok=True)
    fit_audits = []
    for case in cases:
        node = case['anchor']
        z, gs = gradients(host, memory, case, case['fit'])
        a, mu, eigen, residual_eigen, bases, fallback = geometry(gs, node)
        with torch.no_grad():
            errors = [abs(float(host.logit({'source':node,'destination':partner,
                         'timestamp':timestamp},memory))-z[i]) for i,partner in enumerate(case['fit'][:3])]
        assert max(errors) < 1e-10
        np.savez_compressed(HERE/'fit'/f'{node}.npz', gradients=gs, logits=z, agop=a, mean=mu,
                            eigenvalues=eigen, residual_eigenvalues=residual_eigen, **bases)
        fit_audits.append({'anchor':node,'mean_fallback':bool(fallback),'batch_scalar_error':max(errors),
                           'memory_norm':float(torch.linalg.vector_norm(memory[node])),
                           'fit_gradient_norm':float(np.linalg.norm(gs)),
                           'fit_rank':int(np.sum(eigen>max(eigen[0]*1e-10,1e-20)))})
        print(json.dumps({'stage':'fit','anchor':node,'seconds':time.perf_counter()-started}),flush=True)
        check_runtime(started)
    locked = {str(path):sha(path) for path in sorted((HERE/'fit').glob('*.npz'))}
    for path in (HERE/'SOURCE_LOCK.json',HERE/'CASES.json',HERE/'memory.pt',HERE/'PROTOCOL.md'):
        locked[str(path)] = sha(path)
    write(HERE/'FIT_LOCK.json', {'files':locked,'all_bases_fixed_before_heldout':True})
    write(HERE/'FIT_AUDIT.json', {'cases':fit_audits,'native_replay_rows':STOP,
          'seconds':time.perf_counter()-started,'max_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})


if __name__ == '__main__':
    main()
