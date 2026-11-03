"""Engineering evidence on the excluded node before any main geometry."""
import time
import numpy as np
import torch
from core import HERE, Replay, HORIZONS, SEED, read, write, sha


def main():
    initial = torch.load(HERE / 'initial.pt', weights_only=True)
    plan = read(HERE / 'selection.json')
    case = plan['smoke']
    replay = Replay()
    start = time.perf_counter()
    m, t = initial['memory'], initial['last_update']
    comparisons = []
    with torch.no_grad():
        for offset in range(initial['cut'], case['horizons']['16']['stop'], 200):
            proposed, updated = replay.step(m, t, offset)
            native, native_t = replay.native_step(m, t, offset)
            error = float((native - proposed).abs().max())
            assert error == 0 and torch.equal(updated, native_t)
            comparisons.append({'start': offset, 'memory_error': error})
            m, t = proposed, updated
    print({'native_future_batches': len(comparisons), 'seconds': time.perf_counter() - start}, flush=True)
    s0 = initial['memory'][case['node']].detach().clone().requires_grad_(True)
    states = replay.trajectory(initial, case, s0)
    scale = max(1., float(torch.linalg.vector_norm(s0).detach()))
    random = np.random.default_rng(SEED + case['node']).normal(size=172)
    random /= np.linalg.norm(random)
    rows = []
    for horizon in HORIZONS:
        memory, last = states[horizon]
        for pindex in (0, 32):
            partner = case['fit_partners'][pindex]
            timestamp = case['horizons'][str(horizon)]['timestamp']
            values, gradients = {}, {}
            for label, corrected in (('vanilla', False), ('corrected', True)):
                value = replay.predict(memory, last, case, partner, timestamp, corrected)
                gradient = torch.autograd.grad(value, s0, retain_graph=True)[0]
                values[label] = float(value.detach())
                gradients[label] = gradient.detach().numpy().astype(float)
            assert values['vanilla'] == values['corrected']
            unit = np.zeros(172)
            unit[np.argmax(abs(gradients['corrected']))] = 1.
            directions = []
            for label, direction in (('largest_coordinate', unit), ('random', random)):
                differences = []
                for relative in (.001, .0003, .0001, .00003):
                    epsilon = relative * scale
                    observed = []
                    with torch.no_grad():
                        for sign in (1, -1):
                            perturbed = s0.detach() + torch.tensor(sign * epsilon * direction, dtype=s0.dtype)
                            mm, tt = replay.trajectory(initial, case, perturbed, horizon)[horizon]
                            observed.append(float(replay.predict(mm, tt, case, partner, timestamp)))
                    differences.append({'epsilon': epsilon, 'relative_epsilon': relative,
                        'finite_difference': (observed[0] - observed[1]) / (2 * epsilon),
                        'positive_logit': observed[0], 'negative_logit': observed[1]})
                directions.append({'label': label, 'direction': direction.tolist(),
                    'vanilla_derivative': float(gradients['vanilla'] @ direction),
                    'corrected_derivative': float(gradients['corrected'] @ direction), 'differences': differences})
            rows.append({'horizon': horizon, 'partner': partner, 'partner_index': pindex,
                'values': values, 'vanilla_gradient_norm': float(np.linalg.norm(gradients['vanilla'])),
                'corrected_gradient_norm': float(np.linalg.norm(gradients['corrected'])),
                'directions': directions})
            print({'horizon': horizon, 'partner': partner, 'norm': rows[-1]['corrected_gradient_norm'],
                   'seconds': time.perf_counter() - start}, flush=True)
    replay.check()
    write(HERE / 'SMOKE.json', {'case': case, 'native_future_batches': comparisons,
        'gradient_forward_identity': True, 'directions': rows, 'seconds': time.perf_counter() - start,
        'initial_sha256': sha(HERE / 'initial.pt'), 'core_sha256': sha(HERE / 'core.py')})


if __name__ == '__main__':
    main()
