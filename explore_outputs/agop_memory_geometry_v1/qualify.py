"""Locked numerical gate; no geometry or held-out ranking is computed here."""
import time
import numpy as np
import torch
from core import HERE, Replay, HORIZONS, SEED, read, write, sha


def agrees(a, b):
    return abs(a - b) <= .002 + .03 * max(abs(a), abs(b))


def main():
    started = time.perf_counter()
    plan = read(HERE / 'selection.json')
    initial = torch.load(HERE / 'initial.pt', weights_only=True)
    replay = Replay()
    # Audit all batch positions used in the main experiment, including its tail.
    m, t = initial['memory'], initial['last_update']
    comparisons = []
    with torch.no_grad():
        for offset in range(initial['cut'], max(c['horizons']['16']['stop'] for c in plan['cases']), 200):
            proposed, updated = replay.step(m, t, offset)
            native, native_t = replay.native_step(m, t, offset)
            error = float((native - proposed).abs().max())
            assert error == 0 and torch.equal(updated, native_t)
            comparisons.append({'start': offset, 'memory_error': error, 'timestamps_exact': True})
            m, t = proposed, updated
    rows = []
    for case in plan['cases']:
        s0 = initial['memory'][case['node']].detach().clone().requires_grad_(True)
        states = replay.trajectory(initial, case, s0)
        scale = max(1., float(torch.linalg.vector_norm(s0).detach()))
        random = np.random.default_rng(SEED + case['node']).normal(size=172)
        random /= np.linalg.norm(random)
        for horizon in HORIZONS:
            memory, last = states[horizon]
            timestamp = case['horizons'][str(horizon)]['timestamp']
            for pindex in (0, 32):
                partner = case['fit_partners'][pindex]
                gradients, values = {}, {}
                for label, corrected in (('vanilla', False), ('corrected', True)):
                    value = replay.predict(memory, last, case, partner, timestamp, corrected)
                    gradients[label] = torch.autograd.grad(value, s0, retain_graph=True)[0].detach().numpy().astype(float)
                    values[label] = float(value.detach())
                assert values['vanilla'] == values['corrected']
                unit = np.zeros(172)
                unit[np.argmax(abs(gradients['corrected']))] = 1.
                for label, direction in (('largest_coordinate', unit), ('random', random)):
                    differences = []
                    for relative in (.001, .0003):
                        epsilon = relative * scale
                        observed = []
                        with torch.no_grad():
                            for sign in (1, -1):
                                vector = s0.detach() + torch.tensor(sign * epsilon * direction, dtype=s0.dtype)
                                mm, tt = replay.trajectory(initial, case, vector, horizon)[horizon]
                                observed.append(float(replay.predict(mm, tt, case, partner, timestamp)))
                        differences.append((observed[0] - observed[1]) / (2 * epsilon))
                    derivative = float(gradients['corrected'] @ direction)
                    vanilla = float(gradients['vanilla'] @ direction)
                    resolved = max(abs(derivative), *map(abs, differences)) >= .002
                    passed = all(agrees(derivative, d) for d in differences) and agrees(*differences)
                    rows.append({'node': case['node'], 'horizon': horizon, 'partner_index': pindex,
                        'direction': label, 'corrected_derivative': derivative, 'vanilla_derivative': vanilla,
                        'finite_differences': differences, 'resolved': resolved, 'passed': passed,
                        'vanilla_passed': all(agrees(vanilla, d) for d in differences) and agrees(*differences),
                        'gradient_norm': float(np.linalg.norm(gradients['corrected']))})
        print({'node': case['node'], 'failed': sum(not r['passed'] for r in rows if r['node'] == case['node']),
               'seconds': time.perf_counter() - started}, flush=True)
        del states, memory, last, value, s0
    replay.check()
    result = {'passed': all(r['passed'] for r in rows), 'native_future_batches': comparisons,
              'gradient_forward_identity': True, 'directions': rows, 'seconds': time.perf_counter() - started,
              'protocol_sha256': sha(HERE / 'NUMERICAL_PROTOCOL.json'), 'source_sha256': sha(__file__)}
    write(HERE / 'QUALIFICATION.json', result)
    print({'passed': result['passed'], 'directions': len(rows)}, flush=True)


if __name__ == '__main__':
    main()
