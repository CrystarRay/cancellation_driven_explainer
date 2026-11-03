"""Independent artifact checks, source identity and perturbed native replay."""
import numpy as np
import torch
from core import HERE, Replay, SEED, read, write, sha


def main():
    lock = read(HERE / 'SOURCE_LOCK_v2.json')
    for path, expected in lock['files'].items():
        assert sha(path) == expected, path
    plan = read(HERE / 'selection.json')
    initial = torch.load(HERE / 'initial.pt', weights_only=True)
    for asset in plan['assets'].values():
        assert sha(asset['path']) == asset['sha256']
    basis_checks, cache_queries = 0, 0
    table = read(HERE / 'GEOMETRY.json')['capture_table']
    metric_checks, response_checks = 0, 0
    for case in plan['cases']:
        node = case['node']
        assert not set(case['fit_partners']) & set(case['test_partners'])
        fit = np.load(HERE / f'fit_{node}.npz')
        test = np.load(HERE / f'test_{node}.npz')
        assert fit['gradients'].shape == (4, 64, 172)
        assert test['gradients'].shape == (5, 64, 172)
        cache_queries += 576
        assert np.isfinite(fit['gradients']).all() and np.isfinite(test['gradients']).all()
        for key in fit.files:
            if '_r' not in key:
                continue
            for u in fit[key]:
                assert np.max(abs(u.T @ u - np.eye(u.shape[1]))) < 1e-10
                basis_checks += 1
        flat = fit['gradients'].reshape(-1, 172)
        matrix = flat.T @ flat / len(flat)
        for r in (1, 4, 8, 16):
            u = fit[f'full_r{r}'][0]
            assert np.isclose(np.trace(u.T @ matrix @ u), fit['eigenvalues'][:r].sum(), rtol=1e-10, atol=1e-12)
        for row in (r for r in table if r['node'] == node):
            h = row['horizon']
            test_g = test['gradients'][:4].reshape(-1, 172) if h.startswith('pooled') else test['gradients'][(1, 2, 4, 8, 16).index(int(h))]
            target = test_g.T @ test_g
            bases = fit[f"{row['method']}_r{row['rank']}"]
            independent = np.mean([np.trace(u.T @ target @ u) / np.trace(target) for u in bases])
            assert abs(independent - row['capture']) < 1e-12
            assert -.00000001 <= row['capture'] <= 1.00000001
            metric_checks += 1
        response = np.load(HERE / f'response_{node}.npz')
        protocol = read(HERE / 'NUMERICAL_PROTOCOL.json')
        scale = max(1., float(initial['memory'][node].norm()))
        for row in read(HERE / f'response_{node}.json')['records']:
            tag = f"{row['method']}_d{row['direction']}_e{row['relative_epsilon']}"
            hi = (1, 2, 4, 8, 16).index(row['horizon'])
            actual, predicted = response[tag + '_actual'][:, hi], response[tag + '_predicted'][:, hi]
            direction = response[tag + '_direction']
            bases = fit[f"{row['method']}_r8"]
            u = bases[min(row['direction'], len(bases) - 1)]
            assert abs(direction @ direction - 1) < 1e-10
            assert np.linalg.norm(direction - u @ (u.T @ direction)) < 1e-10
            independent = test['gradients'][hi, protocol['response_partner_indices']] @ direction * scale * row['relative_epsilon']
            assert np.max(abs(predicted - np.stack((independent, -independent)))) < 1e-12
            assert abs(float(np.mean(actual ** 2)) - row['actual_mean_square']) < 1e-12
            assert abs(float(np.mean((actual - predicted) ** 2)) - row['linear_error_mean_square']) < 1e-12
            response_checks += 1
    # The serialization fix must reproduce every array of the abandoned fit.
    old = np.load(HERE / 'failed_serialization_attempt/fit_8802.npz')
    new = np.load(HERE / 'fit_8802.npz')
    assert old.files == new.files
    assert all(np.array_equal(old[k], new[k]) for k in old.files)
    # Native updates on an independently chosen finite-perturbation trajectory.
    replay = Replay()
    case = plan['cases'][0]
    vector = initial['memory'][case['node']].clone()
    direction = np.random.default_rng(SEED + 50000).normal(size=172)
    direction /= np.linalg.norm(direction)
    vector += torch.tensor(.01 * max(1., float(vector.norm())) * direction, dtype=vector.dtype)
    memory, last = replay.start(initial, case['node'], vector)
    stop = case['horizons']['16']['stop']
    selected = {initial['cut'], initial['cut'] + 200, stop - 400, stop - 200}
    checks = []
    with torch.no_grad():
        for offset in range(initial['cut'], stop, 200):
            proposed, updated = replay.step(memory, last, offset)
            if offset in selected:
                native, native_t = replay.native_step(memory, last, offset)
                error = float((native - proposed).abs().max())
                assert error == 0 and torch.equal(updated, native_t)
                checks.append({'batch_start': offset, 'memory_error': error, 'timestamps_exact': True})
            memory, last = proposed, updated
    replay.check()
    write(HERE / 'FINAL_AUDIT.json', {'passed': True, 'source_hash_checks': len(lock['files']),
        'asset_hash_checks': len(plan['assets']), 'orthonormal_basis_checks': basis_checks,
        'independent_capture_checks': metric_checks, 'cached_gradient_queries': cache_queries,
        'response_record_checks': response_checks,
        'serialization_fix_arrays_identical': True, 'perturbed_native_batches': checks,
        'fixed_checkpoint_restoration': True})
    print('All final artifact and native perturbation checks passed.')


if __name__ == '__main__':
    main()
