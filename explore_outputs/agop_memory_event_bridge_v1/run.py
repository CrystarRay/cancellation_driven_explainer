"""Frozen stages: qualify; fit and lock selections; exhaustively evaluate."""
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

from bridge import (HERE, PARENT, SEED, BUDGETS, Pilot, read, write, sha,
                    all_removed, memory_modes, scores, choose, build_neighbor_finder)


def context_masks(case):
    rng = np.random.default_rng(SEED + case['anchor'] * 10000 + case['partner'])
    masks = [0]
    while len(masks) < 16:
        mask = int(np.sum((rng.random(8) < .25) * (1 << np.arange(8))))
        if mask not in masks:
            masks.append(mask)
    return masks


def dropped(case, mask):
    return [e for j, e in enumerate(case['events']) if mask & (1 << j)]


def finite_differences(pilot, case, state, mask, gradient, directions):
    memory, last = state
    scale = max(float(torch.linalg.vector_norm(memory[pilot.rows])) / np.sqrt(len(pilot.rows)), 1e-6)
    results = []
    for name, vector in directions:
        norm = np.linalg.norm(vector)
        if norm == 0:
            vector = np.zeros_like(vector); vector[0] = 1.
        else:
            vector = vector / norm
        expected = float(gradient @ vector)
        observed = []
        for fraction in (.001, .0003):
            epsilon = fraction * scale
            delta = torch.from_numpy((vector * epsilon).reshape(len(pilot.rows), 172)).to(memory.dtype)
            pair = []
            for sign in (1., -1.):
                altered = memory.index_copy(0, torch.as_tensor(pilot.rows), memory[pilot.rows] + sign * delta)
                pair.append(float(pilot.value(case, (altered, last), dropped(case, mask))))
            observed.append(float((pair[0] - pair[1]) / (2 * epsilon)))
        numbers = [expected, *observed]
        tolerance = .002 + .03 * max(map(abs, numbers))
        results.append({'mask': mask, 'direction': name, 'expected': expected, 'finite_differences': observed,
                        'passed': bool(max(numbers) - min(numbers) <= tolerance),
                        'resolved': bool(max(map(abs, numbers)) >= .002), 'tolerance': float(tolerance)})
    return results


def engine_audit(pilot, case):
    checks = []
    for mask in (0, 85, 255):
        state = pilot.state(dropped(case, mask))
        native = pilot.state(dropped(case, mask), native=True)
        assert torch.equal(state[0], native[0]) and torch.equal(state[1], native[1])
        fresh_events = pilot.events.iloc[:pilot.stop]
        fresh_events = fresh_events.loc[~fresh_events['idx'].isin(dropped(case, mask))]
        fresh = build_neighbor_finder(fresh_events, type(pilot.replay.host.neighbor_finder))
        with pilot.finder(dropped(case, mask)):
            fast = pilot.model.ngh_finder
            for timestamp in (pilot.timestamp, float(pilot.events.iloc[pilot.start].ts)):
                nodes = np.concatenate((pilot.rows, [case['source'], case['destination']]))
                times = np.full(len(nodes), timestamp)
                a = fast.get_temporal_neighbor(nodes, times, num_neighbors=10)
                b = fresh.get_temporal_neighbor(nodes, times, num_neighbors=10)
                for aa, bb in zip(a, b):
                    np.testing.assert_array_equal(aa, bb)
        fast_value = float(pilot.value(case, state, dropped(case, mask)))
        try:
            pilot.model.set_neighbor_finder(fresh)
            with torch.no_grad(), pilot.replay.bind(*native):
                native_value = float(pilot.model.get_prob(np.array([case['source']]),
                    np.array([case['destination']]), np.array([pilot.timestamp]), logit=True)[0].reshape(()))
            assert fast_value == native_value
        finally:
            pilot.model.set_neighbor_finder(pilot.replay.host.neighbor_finder)
        checks.append({'mask': mask, 'state_max_error': 0., 'finder_exact': True, 'logit_error': 0.})
    pilot.replay.check()
    return checks


def qualify():
    started = time.perf_counter()
    protocol = read(HERE / 'PROTOCOL.json')
    expected = read(HERE / 'SOURCE_AMENDMENT.json')['bridge_sha256'] if (HERE / 'SOURCE_AMENDMENT.json').exists() else protocol['source_sha256']
    assert expected == sha(HERE / 'bridge.py')
    pilot = Pilot()
    case = protocol['smoke']
    native_checks = engine_audit(pilot, case)
    base = pilot.state()
    singleton = pilot.state(dropped(case, 1))
    delta = (singleton[0][pilot.rows] - base[0][pilot.rows]).numpy().astype(float).reshape(-1)
    checks = []
    for mask in context_masks(case)[:4]:
        state = pilot.state(dropped(case, mask))
        _, gradient = pilot.gradient(case, state, dropped(case, mask))
        coordinate = np.zeros_like(gradient); coordinate[np.argmax(np.abs(gradient))] = 1.
        checks.extend(finite_differences(pilot, case, state, mask, gradient,
            [('gradient', gradient), ('maximum_coordinate', coordinate), ('singleton_state_change', delta)]))
    passed = all(c['passed'] for c in checks)
    write(HERE / 'QUALIFICATION.json', {'passed': passed, 'case': case['id'], 'finite_differences': checks,
        'native_checks': native_checks, 'seconds': time.perf_counter() - started, 'counts': dict(pilot.counts)})
    assert passed, 'Smoke finite difference qualification failed; inspect before main experiment.'
    paths = [HERE / n for n in ('PLAN.md', 'PROTOCOL.json', 'bridge.py', 'run.py', 'test_bridge.py')]
    paths += [PARENT / n for n in ('core.py', 'initial.pt')]
    paths += [HERE.parent / 'agop_tgn_completion_v1' / 'correction_v2.py']
    write(HERE / 'SOURCE_LOCK.json', {str(p): sha(p) for p in paths})
    print(json.dumps({'qualification': passed, 'checks': len(checks), 'seconds': time.perf_counter() - started}), flush=True)


def check_lock():
    assert read(HERE / 'QUALIFICATION.json')['passed']
    for name, digest in read(HERE / 'SOURCE_LOCK.json').items():
        assert sha(Path(name)) == digest, name


def fit():
    check_lock()
    protocol = read(HERE / 'PROTOCOL.json')
    pilot = Pilot()
    base = pilot.state()
    (HERE / 'fit').mkdir(exist_ok=False)
    started = time.perf_counter()
    locks = []
    for index, case in enumerate(protocol['cases']):
        before = time.perf_counter()
        counts_before = dict(pilot.counts)
        original = float(pilot.value(case, base))
        delta, direct, singleton_logits = [], [], []
        for j in range(8):
            removed = dropped(case, 1 << j)
            state = pilot.state(removed)
            delta.append((state[0][pilot.rows].double() - base[0][pilot.rows].double()).numpy().reshape(-1))
            direct.append(float(pilot.value(case, (base[0], state[1]), removed)) - original)
            singleton_logits.append(float(pilot.value(case, state, removed)))
        delta, direct = np.array(delta), np.array(direct)
        gradients, context_logits = [], []
        masks = context_masks(case)
        fd = []
        for mask in masks:
            state = base if mask == 0 else pilot.state(dropped(case, mask))
            value, gradient = pilot.gradient(case, state, dropped(case, mask))
            gradients.append(gradient); context_logits.append(value)
            if mask == 0:
                coordinate = np.zeros_like(gradient); coordinate[np.argmax(np.abs(gradient))] = 1.
                fd = finite_differences(pilot, case, state, mask, gradient,
                     [('gradient', gradient), ('maximum_coordinate', coordinate), ('singleton_state_change', delta[0])])
        g = np.array(gradients)
        predicted, response, eigenvalues = scores(g, delta, direct)
        predicted['singleton_native'] = all_removed() @ np.abs(np.array(singleton_logits) - original)
        predicted['recency'] = all_removed() @ np.arange(1., 9.)
        selection = {method: {str(k): choose(score, k, case['events']) for k in BUDGETS}
                     for method, score in predicted.items()}
        path = HERE / 'fit' / (case['id'] + '.npz')
        np.savez_compressed(path, gradients=g, singleton_memory_delta=delta,
            singleton_read_context=direct, singleton_logits=singleton_logits, original=original,
            context_masks=masks, context_logits=context_logits, response=response, eigenvalues=eigenvalues,
            **{f'score_{name}': score for name, score in predicted.items()})
        record = {'id': case['id'], 'selections': selection, 'npz_sha256': sha(path),
            'seconds': time.perf_counter() - before, 'counts': {k: v - counts_before.get(k, 0) for k, v in pilot.counts.items()},
            'finite_differences': fd, 'all_finite_differences_pass': all(x['passed'] for x in fd),
            'rank8_fit_energy': float(eigenvalues[:8].sum() / eigenvalues.sum()) if eigenvalues.sum() else None}
        write(path.with_suffix('.json'), record)
        locks.append({'id': case['id'], 'npz_sha256': sha(path), 'json_sha256': sha(path.with_suffix('.json'))})
        pilot.replay.check()
        print(json.dumps({'fit': index + 1, 'id': case['id'], 'seconds': record['seconds'],
                          'fd_pass': record['all_finite_differences_pass'], 'rank8_fit_energy': record['rank8_fit_energy']}), flush=True)
    write(HERE / 'SELECTION_LOCK.json', {'files': locks, 'seconds': time.perf_counter() - started,
          'counts': dict(pilot.counts), 'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})


def evaluate():
    check_lock()
    protocol = read(HERE / 'PROTOCOL.json')
    locks = read(HERE / 'SELECTION_LOCK.json')
    for record in locks['files']:
        path = HERE / 'fit' / (record['id'] + '.npz')
        assert sha(path) == record['npz_sha256']
        assert sha(path.with_suffix('.json')) == record['json_sha256']
    pilot = Pilot()
    base = pilot.state()
    (HERE / 'evaluation').mkdir(exist_ok=False)
    started = time.perf_counter()
    audits = []
    for index, case in enumerate(protocol['cases']):
        before = time.perf_counter()
        cache = np.load(HERE / 'fit' / (case['id'] + '.npz'))
        g = cache['gradients']; d = cache['singleton_memory_delta']; h = cache['singleton_read_context']
        original = float(cache['original'])
        u, _ = memory_modes(g, 8)
        reduced_g = g @ u
        logits, direct_exact, exact_full, exact_rank8, nonadditivity = [], [], [], [], []
        for mask in range(256):
            removed = dropped(case, mask)
            state = base if mask == 0 else pilot.state(removed)
            logit = float(pilot.value(case, state, removed))
            context = float(pilot.value(case, (base[0], state[1]), removed)) - original
            delta = (state[0][pilot.rows].double() - base[0][pilot.rows].double()).numpy().reshape(-1)
            exact_full.append(float(np.mean((g @ delta + context) ** 2)))
            exact_rank8.append(float(np.mean((reduced_g @ (u.T @ delta) + context) ** 2)))
            additive = all_removed()[mask] @ d
            nonadditivity.append(float(np.linalg.norm(delta - additive)))
            logits.append(logit); direct_exact.append(context)
            if mask == 0:
                assert logit == original and context == 0. and not np.any(delta)
            if mask and mask & (mask - 1) == 0:
                j = mask.bit_length() - 1
                assert logit == float(cache['singleton_logits'][j])
                np.testing.assert_array_equal(delta, d[j])
                assert context == h[j]
        path = HERE / 'evaluation' / (case['id'] + '.npz')
        np.savez_compressed(path, logits=logits, direct_exact=direct_exact, exact_full=exact_full,
                            exact_rank8=exact_rank8, memory_nonadditivity=nonadditivity)
        # Independently native-replay the primary selection plus all-selected/all-removed.
        record = read(HERE / 'fit' / (case['id'] + '.json'))
        masks = sorted({0, 255, record['selections']['agop_rank8']['4']})
        errors = []
        for mask in masks:
            native = pilot.state(dropped(case, mask), native=True)
            value = float(pilot.value(case, native, dropped(case, mask)))
            assert value == logits[mask]
            errors.append({'mask': mask, 'native_logit_error': value - logits[mask]})
        audits.append({'id': case['id'], 'checks': errors})
        write(path.with_suffix('.json'), {'id': case['id'], 'seconds': time.perf_counter() - before,
                    'npz_sha256': sha(path), 'native_replay_checks': errors})
        pilot.replay.check()
        print(json.dumps({'evaluated': index + 1, 'id': case['id'],
                         'seconds': time.perf_counter() - before, 'empty_panel_logit_delta': logits[-1] - original}), flush=True)
    write(HERE / 'EVALUATION_AUDIT.json', {'passed': True, 'native_replays': audits,
        'seconds': time.perf_counter() - started, 'counts': dict(pilot.counts),
        'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})


if __name__ == '__main__':
    {'qualify': qualify, 'fit': fit, 'evaluate': evaluate}[sys.argv[1]]()
