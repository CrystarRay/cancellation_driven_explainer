"""Locate response increases on fitting partners, then patch held-out states."""
import csv
from itertools import product, combinations
from math import factorial
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
GEOMETRY = OUT.parent / 'agop_memory_geometry_v1'
TEMPORAL = OUT.parent / 'agop_memory_temporal_v1'
sys.path.insert(0, str(GEOMETRY))
from core import Replay, read, write, sha

FIT_INDICES = [0, 8, 16, 24, 32, 40, 48, 56]
TEST_INDICES = list(range(1, 64, 4))
EPSILONS = (.001, .0003)
CORNERS = list(product((0, 1), repeat=3))
FACTORS = ('anchor_change', 'other_nodes_change', 'readout_context')


def csv_write(path, rows):
    with Path(path).open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def shapley(values):
    """Exact symmetric decomposition; negative contributions remain negative."""
    result = np.zeros(3)
    for factor in range(3):
        others = [i for i in range(3) if i != factor]
        for size in range(3):
            weight = factorial(size) * factorial(2 - size) / factorial(3)
            for subset in combinations(others, size):
                before = [0, 0, 0]
                for index in subset:
                    before[index] = 1
                after = before.copy()
                after[factor] = 1
                result[factor] += weight * (values[CORNERS.index(tuple(after))] - values[CORNERS.index(tuple(before))])
    return result


def patch_state(base, before_delta, after_delta, node, anchor_after, others_after):
    # Differences and addition in float64 avoid float32 subtraction roundoff.
    delta = (after_delta if others_after else before_delta).clone()
    delta[node] = (after_delta if anchor_after else before_delta)[node]
    return (base.double() + delta).to(base.dtype)


def prepare():
    checked = {}
    for parent in (GEOMETRY, TEMPORAL):
        manifest = read(parent / 'MANIFEST.json')
        for name, item in manifest['files'].items():
            assert sha(parent / name) == item['sha256'], (parent, name)
        checked[parent.name] = {'manifest_sha256': sha(parent / 'MANIFEST.json'), 'files': len(manifest['files'])}
    for path, expected in read(GEOMETRY / 'SOURCE_LOCK_v2.json')['files'].items():
        assert sha(path) == expected, path
    plan = read(GEOMETRY / 'selection.json')
    for item in plan['assets'].values():
        assert sha(item['path']) == item['sha256']
    replay = Replay()
    events = replay.events
    cases = []
    for case in plan['cases']:
        boundaries, skipped = [], []
        count = 0
        for offset in range(plan['cut'], case['horizons']['16']['stop'], 200):
            batch = events.iloc[offset:offset+200]
            count += int(bool((batch[case['role']] == case['node']).any()))
            stop = offset + 200
            if stop < case['horizons']['1']['stop']:
                continue
            if not events.iloc[stop-1].ts < events.iloc[stop].ts:
                skipped.append(stop)
                continue
            boundaries.append({'stop': stop, 'anchor_updates': count,
                'timestamp': float((events.iloc[stop-1].ts + events.iloc[stop].ts) / 2)})
        assert count == 16 and len(boundaries) > 1
        cases.append({'node': case['node'], 'boundaries': boundaries, 'tied_boundaries_skipped': skipped,
            'basis_sha256': sha(TEMPORAL / f"bases_{case['node']}.npz")})
    replay.check()
    protocol = {'status': 'exploratory mechanism diagnostic, fitting-selected windows',
        'parents': checked, 'cases': cases, 'fit_indices': FIT_INDICES, 'test_indices': TEST_INDICES,
        'epsilons': list(EPSILONS), 'corners': CORNERS, 'factor_names': FACTORS,
        'primary_step': .001, 'rank': 8, 'scope': 'one checkpoint, one temporal origin, five existing nodes',
        'window_rule': 'largest adjacent fitting unit-response-energy increase, earliest tie; retain nonpositive maximum',
        'source_sha256': sha(__file__), 'plan_sha256': sha(OUT / 'PLAN.md'),
        'expected_fitting_perturbed_queries': sum(len(c['boundaries']) for c in cases) * 8 * 2 * len(FIT_INDICES),
        'expected_patched_queries': len(cases) * 2 * 8 * 2 * 8 * len(TEST_INDICES)}
    write(OUT / 'PROTOCOL.json', protocol)
    print({'boundaries': [len(c['boundaries']) for c in cases],
        'fit_queries': protocol['expected_fitting_perturbed_queries'],
        'patch_queries': protocol['expected_patched_queries']}, flush=True)


def verify():
    protocol = read(OUT / 'PROTOCOL.json')
    assert sha(__file__) == protocol['source_sha256']
    assert sha(OUT / 'PLAN.md') == protocol['plan_sha256']
    for parent in (GEOMETRY, TEMPORAL):
        assert sha(parent / 'MANIFEST.json') == protocol['parents'][parent.name]['manifest_sha256']
    for item in protocol['cases']:
        assert sha(TEMPORAL / f"bases_{item['node']}.npz") == item['basis_sha256']
    return protocol


def score(replay, state, case, partners, timestamp):
    return np.array([float(replay.predict(*state, case, partner, timestamp)) for partner in partners])


def trajectory_reads(replay, initial, case, vector, boundaries, partners):
    memory, last = replay.start(initial, case['node'], vector)
    by_stop = {b['stop']: b for b in boundaries}
    output = []
    for offset in range(initial['cut'], boundaries[-1]['stop'], 200):
        memory, last = replay.step(memory, last, offset)
        if offset + 200 in by_stop:
            b = by_stop[offset + 200]
            output.append(score(replay, (memory, last), case, partners, b['timestamp']))
    return np.array(output)


def fit():
    protocol = verify()
    plan = read(GEOMETRY / 'selection.json')
    initial = torch.load(GEOMETRY / 'initial.pt', weights_only=True)
    replay = Replay()
    windows = []
    started = time.perf_counter()
    for case, config in zip(plan['cases'], protocol['cases']):
        node = case['node']
        assert node == config['node']
        assert not (OUT / f'fit_{node}.npz').exists()
        boundaries = config['boundaries']
        partners = [case['fit_partners'][i] for i in FIT_INDICES]
        vector = initial['memory'][node].clone()
        scale = max(1., float(vector.norm()))
        epsilon = .001 * scale
        u = np.load(TEMPORAL / f'bases_{node}.npz')['late_residual_r8'][0]
        changes = np.zeros((8, 2, len(boundaries), len(partners)))
        identity_checks = 0
        with torch.no_grad():
            baseline = trajectory_reads(replay, initial, case, vector, boundaries, partners)
            old = np.load(GEOMETRY / f'fit_{node}.npz')
            for hi, h in enumerate((1, 2, 4, 8)):
                j = [b['stop'] for b in boundaries].index(case['horizons'][str(h)]['stop'])
                assert np.array_equal(baseline[j], old['logits'][hi, FIT_INDICES])
                identity_checks += len(partners)
            for di, direction in enumerate(u.T):
                for si, sign in enumerate((1, -1)):
                    changed = vector + torch.tensor(sign * epsilon * direction, dtype=vector.dtype)
                    changes[di, si] = trajectory_reads(replay, initial, case, changed, boundaries, partners) - baseline
                print({'stage': 'fit', 'node': node, 'direction_complete': di+1,
                    'seconds': round(time.perf_counter() - started, 2)}, flush=True)
        energy = np.mean(changes ** 2, axis=(0, 1, 3)) / epsilon ** 2
        increases = np.diff(energy)
        index = int(np.argmax(increases))
        np.savez_compressed(OUT / f'fit_{node}.npz', baseline=baseline, changes=changes, unit_energy=energy, scale=scale)
        window = {'node': node, 'before': boundaries[index], 'after': boundaries[index+1],
            'before_index': index, 'after_index': index+1,
            'fit_before_energy': float(energy[index]), 'fit_after_energy': float(energy[index+1]),
            'fit_increase': float(increases[index]), 'fit_positive_increase': bool(increases[index] > 0),
            'fit_cache_sha256': sha(OUT / f'fit_{node}.npz'), 'native_fit_cache_identity_checks': identity_checks}
        events = replay.events.iloc[window['before']['stop']:window['after']['stop']]
        records = [{**{k: float(row[k]) if k == 'ts' else int(row[k]) for k in ('u', 'i', 'idx', 'ts')},
                    'anchor_incident': bool(row.u == node or row.i == node)} for _, row in events.iterrows()]
        csv_write(OUT / f'events_{node}.csv', records)
        window['event_count'] = len(records)
        window['anchor_incident_events'] = sum(r['anchor_incident'] for r in records)
        windows.append(window)
        replay.check()
    write(OUT / 'WINDOW_LOCK.json', {'protocol_sha256': sha(OUT / 'PROTOCOL.json'), 'windows': windows,
        'heldout_responses_used_to_choose_windows': False, 'seconds': time.perf_counter() - started,
        'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    print('All windows selected on fitting responses and locked.', flush=True)


def endpoint_states(replay, initial, case, vector, stops):
    memory, last = replay.start(initial, case['node'], vector)
    states = {}
    for offset in range(initial['cut'], max(stops), 200):
        memory, last = replay.step(memory, last, offset)
        if offset + 200 in stops:
            states[offset+200] = (memory, last)
    return [states[s] for s in stops]


def intervene():
    protocol = verify()
    lock = read(OUT / 'WINDOW_LOCK.json')
    assert sha(OUT / 'PROTOCOL.json') == lock['protocol_sha256']
    for item in lock['windows']:
        assert sha(OUT / f"fit_{item['node']}.npz") == item['fit_cache_sha256']
    plan = read(GEOMETRY / 'selection.json')
    initial = torch.load(GEOMETRY / 'initial.pt', weights_only=True)
    replay = Replay()
    started_all = time.perf_counter()
    for case, window in zip(plan['cases'], lock['windows']):
        node = case['node']
        started = time.perf_counter()
        assert node == window['node']
        assert not (OUT / f'patch_{node}.npz').exists()
        stops = [window['before']['stop'], window['after']['stop']]
        times = [window['before']['timestamp'], window['after']['timestamp']]
        partners = [case['test_partners'][i] for i in TEST_INDICES]
        fit_partners = [case['fit_partners'][i] for i in FIT_INDICES]
        old_fit = np.load(OUT / f'fit_{node}.npz')
        vector = initial['memory'][node].clone()
        scale = float(old_fit['scale'])
        u = np.load(TEMPORAL / f'bases_{node}.npz')['late_residual_r8'][0]
        changes = np.zeros((2, 8, 2, 8, len(partners)))
        state_gains = np.zeros((2, 8, 2, 2, 3))
        natural_identity_checks = fit_replay_checks = zero_checks = 0
        with torch.no_grad():
            baseline_states = endpoint_states(replay, initial, case, vector, stops)
            baseline = np.array([score(replay, state, case, partners, ts) for state, ts in zip(baseline_states, times)])
            for ri, (state, ts) in enumerate(zip(baseline_states, times)):
                fit_value = score(replay, state, case, fit_partners, ts)
                assert np.array_equal(fit_value, old_fit['baseline'][window[['before_index','after_index'][ri]]])
                fit_replay_checks += len(fit_partners)
                zero = torch.zeros_like(state[0], dtype=torch.float64)
                patched = patch_state(state[0], zero, zero, node, 0, 0)
                assert torch.equal(patched, state[0])
                assert np.array_equal(score(replay, (patched, state[1]), case, partners, ts), baseline[ri])
                zero_checks += len(partners)
            for ei, relative in enumerate(EPSILONS):
                epsilon = relative * scale
                for di, direction in enumerate(u.T):
                    for si, sign in enumerate((1, -1)):
                        changed = vector + torch.tensor(sign * epsilon * direction, dtype=vector.dtype)
                        states = endpoint_states(replay, initial, case, changed, stops)
                        deltas = [state[0].double() - base[0].double() for state, base in zip(states, baseline_states)]
                        for ri in range(2):
                            assert torch.equal(states[ri][1], baseline_states[ri][1])
                            total = float(torch.sum(deltas[ri] ** 2)) / epsilon ** 2
                            anchor = float(torch.sum(deltas[ri][node] ** 2)) / epsilon ** 2
                            state_gains[ei, di, si, ri] = (total, anchor, max(0., total-anchor))
                            if ei == 0:
                                value = score(replay, states[ri], case, fit_partners, times[ri])
                                j = window[['before_index','after_index'][ri]]
                                assert np.array_equal(value - old_fit['baseline'][j], old_fit['changes'][di, si, j])
                                fit_replay_checks += len(fit_partners)
                        for ci, (anchor_after, others_after, ri) in enumerate(CORNERS):
                            base = baseline_states[ri]
                            mixed = patch_state(base[0], deltas[0], deltas[1], node, anchor_after, others_after)
                            if anchor_after == others_after == ri:
                                assert torch.equal(mixed, states[ri][0])
                                natural_identity_checks += 1
                            changes[ei, di, si, ci] = score(replay, (mixed, base[1]), case, partners, times[ri]) - baseline[ri]
                print({'stage': 'patch', 'node': node, 'relative_step': relative,
                    'seconds': round(time.perf_counter() - started, 2)}, flush=True)
        replay.check()
        np.savez_compressed(OUT / f'patch_{node}.npz', changes=changes, baseline=baseline, scale=scale, state_gains=state_gains)
        write(OUT / f'patch_{node}.json', {'node': node, 'sha256': sha(OUT / f'patch_{node}.npz'),
            'seconds': time.perf_counter()-started, 'zero_checks': zero_checks,
            'fit_endpoint_replay_checks': fit_replay_checks, 'natural_state_identity_checks': natural_identity_checks,
            'fixed_checkpoint_restored': True, 'timestamps_unchanged': True,
            'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
        assert time.perf_counter()-started_all < 1800
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 4*1024**2


if __name__ == '__main__':
    {'prepare': prepare, 'fit': fit, 'intervene': intervene}[sys.argv[1]]()
