"""Exploratory temporal transfer of memory AGOP; never modifies the parent run."""
import csv
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent / 'agop_memory_geometry_v1'
sys.path.insert(0, str(PARENT))
from core import HORIZONS, Replay, SEED, read, sha, write

RANKS = (1, 4, 8, 16)
EPSILONS = (.001, .0003)
RESPONSE_METHODS = ('early', 'late_residual', 'random_complement')


def top_basis(g, rank):
    g = g.reshape(-1, g.shape[-1])
    values, vectors = np.linalg.eigh(g.T @ g / len(g))
    assert values[-rank] > max(values[-1] * 1e-12, 1e-20), 'Requested rank unsupported'
    return vectors[:, -rank:][:, ::-1]


def temporal_bases(g, rank, node):
    result = {f'h{h}': top_basis(g[i], rank)[None] for i, h in enumerate(HORIZONS[:4])}
    early = result['h1'][0]
    remaining = g[3] - (g[3] @ early) @ early.T
    result['late_residual'] = top_basis(remaining, rank)[None]
    random = []
    for seed in range(32):
        noise = np.random.default_rng(SEED + 60000 + node + 1000 * seed).normal(size=(g.shape[-1], rank))
        noise -= early @ (early.T @ noise)
        random.append(np.linalg.qr(noise)[0])
    result['random_complement'] = np.stack(random)
    for name, bases in result.items():
        for u in bases:
            assert np.max(np.abs(u.T @ u - np.eye(rank))) < 1e-9
            if name in ('late_residual', 'random_complement'):
                assert np.max(np.abs(early.T @ u)) < 1e-9
    return result


def csv_write(path, rows):
    with path.open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare():
    manifest = read(PARENT / 'MANIFEST.json')
    for name, item in manifest['files'].items():
        assert sha(PARENT / name) == item['sha256'], name
    source = read(PARENT / 'SOURCE_LOCK_v2.json')
    for path, expected in source['files'].items():
        assert sha(path) == expected, path
    plan = read(PARENT / 'selection.json')
    for item in plan['assets'].values():
        assert sha(item['path']) == item['sha256']
    assert read(PARENT / 'FINAL_AUDIT.json')['passed']
    protocol = {'status': 'exploratory follow-up, previously inspected test set',
        'ranks': list(RANKS), 'primary_rank': 8, 'relative_epsilons': list(EPSILONS),
        'response_methods': list(RESPONSE_METHODS), 'response_directions': 'all eight orthonormal columns',
        'nodes': [c['node'] for c in plan['cases']],
        'partner_indices': read(PARENT / 'NUMERICAL_PROTOCOL.json')['response_partner_indices'],
        'parent_manifest_sha256': sha(PARENT / 'MANIFEST.json'),
        'source_sha256': sha(__file__), 'plan_sha256': sha(OUT / 'PLAN.md'),
        'parent_artifacts_verified': len(manifest['files']), 'parent_sources_verified': len(source['files']),
        'assets_verified': len(plan['assets']), 'random_complement_forward_seed_index': 0}
    write(OUT / 'PROTOCOL.json', protocol)
    locked = []
    for case in plan['cases']:
        node = case['node']
        assert not set(case['fit_partners']) & set(case['test_partners'])
        fit = np.load(PARENT / f'fit_{node}.npz')
        arrays = {}
        for rank in RANKS:
            arrays.update({f'{name}_r{rank}': u for name, u in temporal_bases(fit['gradients'], rank, node).items()})
        path = OUT / f'bases_{node}.npz'
        assert not path.exists()
        np.savez_compressed(path, **arrays)
        locked.append({'node': node, 'sha256': sha(path), 'fit_sha256': sha(PARENT / f'fit_{node}.npz')})
    write(OUT / 'BASIS_LOCK.json', {'protocol_sha256': sha(OUT / 'PROTOCOL.json'), 'cases': locked,
        'test_gradients_used_for_fitting': False, 'new_test_set': False})
    print('Parent evidence verified; all fitting-only bases locked.', flush=True)


def verify_lock():
    protocol = read(OUT / 'PROTOCOL.json')
    assert sha(__file__) == protocol['source_sha256']
    assert sha(OUT / 'PLAN.md') == protocol['plan_sha256']
    lock = read(OUT / 'BASIS_LOCK.json')
    assert sha(OUT / 'PROTOCOL.json') == lock['protocol_sha256']
    manifest = read(PARENT / 'MANIFEST.json')
    assert sha(PARENT / 'MANIFEST.json') == protocol['parent_manifest_sha256']
    for case in lock['cases']:
        node = case['node']
        assert sha(OUT / f'bases_{node}.npz') == case['sha256']
        assert sha(PARENT / f'fit_{node}.npz') == case['fit_sha256']
        name = f'test_{node}.npz'
        assert sha(PARENT / name) == manifest['files'][name]['sha256']
    return protocol


def analyze():
    protocol = verify_lock()
    rows = []
    for node in protocol['nodes']:
        test = np.load(PARENT / f'test_{node}.npz')['gradients']
        fit = np.load(PARENT / f'fit_{node}.npz')
        bases = np.load(OUT / f'bases_{node}.npz')
        for rank in RANKS:
            candidates = {name[:-len(f'_r{rank}')]: bases[name] for name in bases.files if name.endswith(f'_r{rank}')}
            candidates.update({f'pooled_{method}': fit[f'{method}_r{rank}'] for method in ('full', 'diagonal', 'mean', 'pca', 'random')})
            for hi, h in enumerate(HORIZONS):
                g = test[hi]
                total = float(np.mean(np.sum(g * g, axis=1)))
                gram = g.T @ g / len(g)
                for method, spaces in candidates.items():
                    energies = np.array([np.mean(np.sum((g @ u) ** 2, axis=1)) for u in spaces])
                    independent = np.array([np.trace(u.T @ gram @ u) for u in spaces])
                    assert np.allclose(energies, independent, rtol=1e-10, atol=1e-12)
                    assert np.all((energies >= 0) & (energies <= total * (1 + 1e-10)))
                    rows.append({'node': node, 'rank': rank, 'method': method, 'horizon': h,
                        'capture': float(energies.mean() / total), 'capture_seed_sd': float(energies.std() / total),
                        'projected_energy': float(energies.mean()), 'total_energy': total,
                        'subspace_replicates': len(spaces), 'total_energy_resolved': total >= .002 ** 2})
    csv_write(OUT / 'capture_table.csv', rows)
    write(OUT / 'CAPTURE.json', {'rows': rows, 'independent_trace_checks': len(rows)})
    print(f'Temporal capture rows independently checked: {len(rows)}', flush=True)


def response():
    protocol = verify_lock()
    plan = read(PARENT / 'selection.json')
    initial = torch.load(PARENT / 'initial.pt', weights_only=True)
    replay = Replay()
    indices = protocol['partner_indices']
    started_all = time.perf_counter()
    for case in plan['cases']:
        node = case['node']
        started = time.perf_counter()
        assert not (OUT / f'response_{node}.npz').exists()
        fitted = np.load(OUT / f'bases_{node}.npz')
        held = np.load(PARENT / f'test_{node}.npz')
        vector = initial['memory'][node].clone()
        scale = max(1., float(vector.norm()))
        spaces = {'early': fitted['h1_r8'][0], 'late_residual': fitted['late_residual_r8'][0],
                  'random_complement': fitted['random_complement_r8'][0]}
        arrays = {'scale': np.array(scale)}
        with torch.no_grad():
            baseline = replay.trajectory(initial, case, vector)
            for hi, h in enumerate(HORIZONS):
                memory, last = baseline[h]
                for pi in indices:
                    value = float(replay.predict(memory, last, case, case['test_partners'][pi], case['horizons'][str(h)]['timestamp']))
                    assert value == held['logits'][hi, pi], (node, h, pi)
            for method, space in spaces.items():
                changes = np.zeros((2, 8, 2, 5, len(indices)))
                gains = np.zeros((2, 8, 2, 5, 3))
                input_errors = np.zeros((2, 8, 2))
                for ei, relative in enumerate(EPSILONS):
                    epsilon = relative * scale
                    for di, direction in enumerate(space.T):
                        for si, sign in enumerate((1, -1)):
                            perturbed_vector = vector + torch.tensor(sign * epsilon * direction, dtype=vector.dtype)
                            actual_delta = (perturbed_vector.double() - vector.double()).numpy()
                            input_errors[ei, di, si] = np.linalg.norm(actual_delta - sign * epsilon * direction) / epsilon
                            states = replay.trajectory(initial, case, perturbed_vector)
                            for hi, h in enumerate(HORIZONS):
                                memory, last = states[h]
                                assert torch.equal(last, baseline[h][1])
                                timestamp = case['horizons'][str(h)]['timestamp']
                                values = [float(replay.predict(memory, last, case, case['test_partners'][pi], timestamp)) for pi in indices]
                                changes[ei, di, si, hi] = np.asarray(values) - held['logits'][hi, indices]
                                delta = memory.double() - baseline[h][0].double()
                                total = float(torch.sum(delta ** 2)) / epsilon ** 2
                                anchor = float(torch.sum(delta[node] ** 2)) / epsilon ** 2
                                assert total >= anchor - 1e-12
                                gains[ei, di, si, hi] = (total, anchor, max(0., total - anchor))
                    print({'node': node, 'method': method, 'relative_step': relative,
                           'seconds': round(time.perf_counter() - started, 2)}, flush=True)
                arrays[method + '_changes'] = changes
                arrays[method + '_memory_gains'] = gains
                arrays[method + '_input_rounding'] = input_errors
                arrays[method + '_slopes'] = np.einsum('hpd,dr->rhp', held['gradients'][:, indices], space)
        replay.check()
        np.savez_compressed(OUT / f'response_{node}.npz', **arrays)
        write(OUT / f'response_{node}.json', {'node': node, 'seconds': time.perf_counter() - started,
            'zero_checks': len(HORIZONS) * len(indices), 'forward_queries': 3 * 8 * 2 * 2 * 5 * len(indices),
            'checkpoint_restored': True, 'timestamps_unchanged': True,
            'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            'sha256': sha(OUT / f'response_{node}.npz')})
        assert time.perf_counter() - started_all < 1800, '30-minute compute budget exceeded'
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 4 * 1024 ** 2, '4 GiB budget exceeded'
    print('All forward interventions completed.', flush=True)


if __name__ == '__main__':
    {'prepare': prepare, 'analyze': analyze, 'response': response}[sys.argv[1]]()
