"""Separated fit/test stages for the frozen memory-geometry pilot."""
import resource
import sys
import time
import numpy as np
import torch
from core import HERE, HORIZONS, Replay, SEED, read, write, sha

RANKS = (1, 4, 8, 16)
METHODS = ('full', 'diagonal', 'mean', 'pca', 'random')


def eig(gradients):
    g = gradients.reshape(-1, gradients.shape[-1])
    matrix = g.T @ g / len(g)
    values, vectors = np.linalg.eigh(matrix)
    return values[::-1].clip(0), vectors[:, ::-1]


def distance(u, v):
    singular = np.linalg.svd(u.T @ v, compute_uv=False).clip(0, 1)
    return {'projector_distance': float(np.sqrt(np.maximum(0., 1 - np.mean(singular ** 2)))),
            'principal_angles_degrees': np.degrees(np.arccos(singular)).tolist()}


def capture(g, bases):
    g = g.reshape(-1, g.shape[-1])
    total = np.sum(g ** 2)
    if total == 0:
        return None
    return np.array([np.sum((g @ u) ** 2) / total for u in bases])


def make_bases(g, initial, case, plan):
    flat = g.reshape(-1, 172)
    values, vectors = eig(g)
    mean = flat.mean(0)
    mean_norm = np.linalg.norm(mean)
    degenerate = bool(mean_norm <= 1e-12 * max(1e-30, np.sqrt(np.mean(flat ** 2))))
    diagonal = np.eye(172)[:, np.argsort(-np.mean(flat ** 2, axis=0), kind='stable')]
    x = initial['memory'][plan['pca_nodes'][case['role']]].numpy().astype(float)
    _, pca = eig(x - x.mean(0))
    random, augmented = [], []
    for seed in range(32):
        noise = np.random.default_rng(SEED + 10000 + seed).normal(size=(172, 16))
        random.append(np.linalg.qr(noise)[0])
        augmented.append(np.linalg.qr(np.column_stack((mean / mean_norm, noise[:, :15])))[0]
                         if not degenerate else random[-1])
    result = {}
    for r in RANKS:
        for method, bases in (('full', vectors[None]), ('diagonal', diagonal[None]),
                              ('pca', pca[None]), ('mean', np.stack(augmented)), ('random', np.stack(random))):
            result[f'{method}_r{r}'] = bases[:, :, :r]
    return result, values, degenerate


def collect(replay, initial, case, split):
    started = time.perf_counter()
    horizons = HORIZONS[:4] if split == 'fit' else HORIZONS
    s0 = initial['memory'][case['node']].clone().requires_grad_(True)
    states = replay.trajectory(initial, case, s0, max(horizons))
    gradients, logits = [], []
    for h in horizons:
        memory, last = states[h]
        timestamp = case['horizons'][str(h)]['timestamp']
        gh, yh = [], []
        for partner in case[f'{split}_partners']:
            with torch.no_grad():
                native = float(replay.predict(memory, last, case, partner, timestamp))
            value = replay.predict(memory, last, case, partner, timestamp, corrected=True)
            assert float(value.detach()) == native
            gradient = torch.autograd.grad(value, s0, retain_graph=True)[0].detach().numpy().astype(float)
            assert np.isfinite(gradient).all() and np.isfinite(native)
            gh.append(gradient)
            yh.append(native)
        gradients.append(gh)
        logits.append(yh)
        print({'stage': split, 'node': case['node'], 'horizon': h,
               'seconds': time.perf_counter() - started}, flush=True)
    replay.check()
    return np.array(gradients), np.array(logits), {'seconds': time.perf_counter() - started,
        'native_value_identity_checks': len(horizons) * 64,
        'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def fit():
    assert read(HERE / 'QUALIFICATION.json')['passed'], 'Numerical gate failed; geometry is forbidden'
    plan = read(HERE / 'selection.json')
    initial = torch.load(HERE / 'initial.pt', weights_only=True)
    replay = Replay()
    locks = []
    for case in plan['cases']:
        node = case['node']
        output = HERE / f'fit_{node}.npz'
        assert not output.exists()
        g, y, audit = collect(replay, initial, case, 'fit')
        bases, values, degenerate = make_bases(g, initial, case, plan)
        np.savez_compressed(output, gradients=g, logits=y, eigenvalues=values, **bases)
        locks.append({'node': node, 'path': output.name, 'sha256': sha(output),
                      'mean_direction_degenerate': degenerate, 'audit': audit})
        write(HERE / f'fit_{node}_audit.json', locks[-1])
    write(HERE / 'FIT_LOCK.json', {'frozen_before_test': True, 'cases': locks,
        'protocol_sha256': sha(HERE / 'NUMERICAL_PROTOCOL.json'), 'source_sha256': sha(__file__)})


def test():
    lock = read(HERE / 'FIT_LOCK.json')
    assert lock['source_sha256'] == sha(__file__)
    for item in lock['cases']:
        assert sha(HERE / item['path']) == item['sha256']
    plan = read(HERE / 'selection.json')
    initial = torch.load(HERE / 'initial.pt', weights_only=True)
    replay = Replay()
    for case in plan['cases']:
        node = case['node']
        output = HERE / f'test_{node}.npz'
        assert not output.exists()
        g, y, audit = collect(replay, initial, case, 'test')
        np.savez_compressed(output, gradients=g, logits=y)
        write(HERE / f'test_{node}_audit.json', {'node': node, 'sha256': sha(output), **audit})


def analyze():
    plan = read(HERE / 'selection.json')
    results, table = [], []
    for case in plan['cases']:
        node = case['node']
        fitted, held = np.load(HERE / f'fit_{node}.npz'), np.load(HERE / f'test_{node}.npz')
        g, t = fitted['gradients'], held['gradients']
        flat = g.reshape(-1, 172)
        mean = flat.mean(0)
        trace = float(np.mean(np.sum(flat ** 2, axis=1)))
        values, vectors = eig(g)
        probabilities = values / values.sum()
        positive = probabilities > 0
        along_mean = float(np.mean((flat @ (mean / np.linalg.norm(mean))) ** 2)) if np.linalg.norm(mean) else 0.
        record = {'node': node, 'role': case['role'], 'fit_trace': trace,
            'fit_eigenvalues': values.tolist(), 'top1_fraction': float(probabilities[0]),
            'top8_fraction': float(probabilities[:8].sum()),
            'effective_rank': float(np.exp(-np.sum(probabilities[positive] * np.log(probabilities[positive])))),
            'participation_rank': float(1 / np.sum(probabilities ** 2)),
            'mean_outer_trace_fraction': float(mean @ mean / trace),
            'energy_outside_mean_direction': float(1 - along_mean / trace)}
        for hlabel, tt in [('pooled_1_2_4_8', t[:4])] + [(str(h), t[i]) for i, h in enumerate(HORIZONS)]:
            energy = float(np.mean(np.sum(tt.reshape(-1, 172) ** 2, axis=1)))
            for r in RANKS:
                for method in METHODS:
                    captures = capture(tt, fitted[f'{method}_r{r}'])
                    table.append({'node': node, 'horizon': hlabel, 'rank': r, 'method': method,
                        'capture': float(captures.mean()) if captures is not None else None,
                        'seed_sd': float(captures.std()) if captures is not None else None,
                        'mean_gradient_energy': energy, 'resolved': energy >= .002 ** 2})
        left = np.r_[0:16, 32:48]
        right = np.r_[16:32, 48:64]
        record['split_half'] = distance(eig(g[:, left])[1][:, :8], eig(g[:, right])[1][:, :8])
        bootstrap = []
        horizon_bootstrap = [[] for _ in range(4)]
        hspaces = [eig(gh)[1][:, :8] for gh in g]
        rng = np.random.default_rng(SEED + node + 20000)
        for _ in range(100):
            indices = np.r_[rng.integers(0, 32, 32), rng.integers(32, 64, 32)]
            bootstrap.append(distance(vectors[:, :8], eig(g[:, indices])[1][:, :8])['projector_distance'])
            for hi in range(4):
                horizon_bootstrap[hi].append(distance(hspaces[hi], eig(g[hi, indices])[1][:, :8])['projector_distance'])
        record['bootstrap_projector_distance_quantiles'] = np.quantile(bootstrap, [.025, .5, .975]).tolist()
        record['horizon_bootstrap_distance_quantiles'] = [np.quantile(x, [.025, .5, .975]).tolist() for x in horizon_bootstrap]
        record['temporal_geometry'] = []
        for i in range(4):
            for j in range(i + 1, 4):
                record['temporal_geometry'].append({'from': HORIZONS[i], 'to': HORIZONS[j], **distance(hspaces[i], hspaces[j])})
        record['horizon_traces'] = [float(np.mean(np.sum(gh ** 2, axis=1))) for gh in t]
        record['h8_to_h16_capture'] = float(capture(t[4], hspaces[3][None])[0])
        record['sample_curve'] = []
        rng = np.random.default_rng(SEED + node + 30000)
        neighbor_order, nonneighbor_order = rng.permutation(32), rng.permutation(32) + 32
        for n in (32, 64, 128, 256):
            per_group = n // 8
            indices = np.r_[neighbor_order[:per_group], nonneighbor_order[:per_group]]
            subvalues, subspace = eig(g[:, indices])
            record['sample_curve'].append({'queries': n, 'partners': len(indices),
                'heldout_capture_r8': float(capture(t[:4], subspace[None, :, :8])[0]),
                'distance_to_full': distance(vectors[:, :8], subspace[:, :8])['projector_distance'],
                'fit_top8_fraction': float(subvalues[:8].sum() / subvalues.sum())})
        results.append(record)
    write(HERE / 'GEOMETRY.json', {'cases': results, 'capture_table': table})
    import csv
    with (HERE / 'capture_table.csv').open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def response():
    plan, protocol = read(HERE / 'selection.json'), read(HERE / 'NUMERICAL_PROTOCOL.json')
    initial = torch.load(HERE / 'initial.pt', weights_only=True)
    replay = Replay()
    indices = protocol['response_partner_indices']
    for case in plan['cases']:
        started = time.perf_counter()
        node = case['node']
        fitted, held = np.load(HERE / f'fit_{node}.npz'), np.load(HERE / f'test_{node}.npz')
        original = initial['memory'][node].clone()
        scale = max(1., float(torch.linalg.vector_norm(original)))
        records, arrays = [], {}
        with torch.no_grad():
            baseline = replay.trajectory(initial, case, original)
            # Independent unperturbed reads must agree exactly with test cache.
            for hi, h in enumerate(HORIZONS):
                mm, tt = baseline[h]
                for pi in indices:
                    value = float(replay.predict(mm, tt, case, case['test_partners'][pi], case['horizons'][str(h)]['timestamp']))
                    assert value == held['logits'][hi, pi]
            for method in METHODS:
                bases = fitted[f'{method}_r8']
                for di in range(protocol['response_directions_per_method']):
                    coefficients = np.random.default_rng(SEED + node + 40000 + di).normal(size=8)
                    coefficients /= np.linalg.norm(coefficients)
                    direction = bases[min(di, len(bases) - 1)] @ coefficients
                    assert abs(np.linalg.norm(direction) - 1) < 1e-10
                    slope = held['gradients'][:, indices] @ direction
                    for relative in protocol['response_relative_epsilons']:
                        epsilon = relative * scale
                        changes, propagation = [], []
                        for sign in (1, -1):
                            vector = original + torch.tensor(sign * epsilon * direction, dtype=original.dtype)
                            perturbed = replay.trajectory(initial, case, vector)
                            ys, ps = [], []
                            for hi, h in enumerate(HORIZONS):
                                memory, last = perturbed[h]
                                timestamp = case['horizons'][str(h)]['timestamp']
                                ys.append([float(replay.predict(memory, last, case, case['test_partners'][pi], timestamp)) for pi in indices])
                                difference = memory - baseline[h][0]
                                total = float(torch.sum(difference.double() ** 2)) / epsilon ** 2
                                anchor = float(torch.sum(difference[node].double() ** 2)) / epsilon ** 2
                                ps.append([total, anchor, max(0., total - anchor)])
                            changes.append(np.array(ys) - held['logits'][:, indices])
                            propagation.append(ps)
                        actual = np.array(changes)
                        predicted = np.stack((epsilon * slope, -epsilon * slope))
                        tag = f'{method}_d{di}_e{relative}'
                        arrays[tag + '_actual'] = actual
                        arrays[tag + '_predicted'] = predicted
                        arrays[tag + '_direction'] = direction
                        arrays[tag + '_propagation'] = np.array(propagation)
                        for hi, h in enumerate(HORIZONS):
                            a, p = actual[:, hi], predicted[:, hi]
                            actual_energy, predicted_energy = float(np.mean(a ** 2)), float(np.mean(p ** 2))
                            fitted_energy = float(np.mean((fitted['gradients'].reshape(-1, 172) @ direction) ** 2) * epsilon ** 2)
                            records.append({'node': node, 'method': method, 'direction': di,
                                'relative_epsilon': relative, 'horizon': h,
                                'actual_mean_square': actual_energy, 'predicted_mean_square': predicted_energy,
                                'fit_agop_predicted_mean_square': fitted_energy,
                                'linear_error_mean_square': float(np.mean((a - p) ** 2)),
                                'central_derivative_error_mean_square': float(np.mean(((actual[0, hi] - actual[1, hi]) / (2 * epsilon) - slope[hi]) ** 2)),
                                'whole_graph_memory_gain': float(np.mean(np.array(propagation)[:, hi, 0])),
                                'anchor_memory_gain': float(np.mean(np.array(propagation)[:, hi, 1])),
                                'other_nodes_memory_gain': float(np.mean(np.array(propagation)[:, hi, 2]))})
                print({'stage': 'response', 'node': node, 'method': method,
                       'seconds': time.perf_counter() - started}, flush=True)
        replay.check()
        np.savez_compressed(HERE / f'response_{node}.npz', **arrays)
        write(HERE / f'response_{node}.json', {'records': records, 'seconds': time.perf_counter() - started,
            'zero_perturbation_checks': len(indices) * len(HORIZONS),
            'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})


if __name__ == '__main__':
    {'fit': fit, 'test': test, 'analyze': analyze, 'response': response}[sys.argv[1]]()
