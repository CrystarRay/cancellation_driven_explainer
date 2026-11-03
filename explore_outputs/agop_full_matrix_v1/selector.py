"""Fixed cardinality quadratic selector; no model or deletion feedback."""
import numpy as np


def objective(matrix, indices):
    return float(matrix[np.ix_(indices, indices)].sum())


def top(values, count, ids):
    return sorted(range(len(ids)), key=lambda i: (-float(values[i]), ids[i]))[:count]


def greedy(matrix, count, ids):
    chosen = []
    gains = np.diag(matrix).copy()
    for _ in range(count):
        available = [i for i in range(len(ids)) if i not in chosen]
        added = min(available, key=lambda i: (-float(gains[i]), ids[i]))
        chosen.append(added)
        gains += 2 * matrix[:, added]
    return sorted(chosen)


def swap_gains(matrix, chosen):
    inside = np.array(sorted(chosen), dtype=int)
    outside = np.array(sorted(set(range(len(matrix))) - set(chosen)), dtype=int)
    sums = matrix[:, inside].sum(axis=1)
    diag = np.diag(matrix)
    gains = (-2 * sums[inside, None] + diag[inside, None]
             + 2 * sums[outside][None, :] + diag[outside][None, :]
             - 2 * matrix[np.ix_(inside, outside)])
    return inside, outside, gains


def improve(matrix, initial, max_swaps=20):
    chosen = sorted(initial)
    initial_value = objective(matrix, chosen)
    swaps = 0
    for _ in range(max_swaps):
        inside, outside, gains = swap_gains(matrix, chosen)
        if not gains.size:
            break
        row, col = np.unravel_index(np.argmax(gains), gains.shape)
        value = objective(matrix, chosen)
        if gains[row, col] <= 1e-12 * max(1., abs(value)):
            break
        replacement = sorted((set(chosen) - {int(inside[row])}) | {int(outside[col])})
        observed = objective(matrix, replacement) - value
        np.testing.assert_allclose(observed, gains[row, col], rtol=1e-8, atol=1e-9)
        chosen = replacement
        swaps += 1
    _, _, remaining = swap_gains(matrix, chosen)
    remaining_gain = max(0., float(remaining.max())) if remaining.size else 0.
    value = objective(matrix, chosen)
    return {'indices': chosen, 'objective': value, 'initial_objective': initial_value,
            'swaps': swaps, 'remaining_gain': remaining_gain,
            'locally_optimal': remaining_gain <= 1e-12 * max(1., abs(value))}


def select(gradients, count, ids):
    gradients = np.asarray(gradients, dtype=np.float64)
    assert gradients.ndim == 2 and np.isfinite(gradients).all()
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert gradients.shape[1] == len(ids) and 0 < count <= len(ids)
    matrix = gradients.T @ gradients / len(gradients)
    mean = gradients.mean(axis=0)
    starts = {'greedy': greedy(matrix, count, ids),
              'diagonal': top(np.diag(matrix), count, ids),
              'signed_positive': top(mean, count, ids),
              'signed_negative': top(-mean, count, ids)}
    runs = {name: improve(matrix, chosen) for name, chosen in starts.items()}
    winner = min(runs, key=lambda name: (-runs[name]['objective'],
                                        tuple(ids[i] for i in runs[name]['indices'])))
    best = runs[winner]
    indices = best['indices']
    independent = float(np.mean(gradients[:, indices].sum(axis=1) ** 2))
    np.testing.assert_allclose(best['objective'], independent, rtol=1e-10, atol=1e-10)
    diagonal_start = objective(matrix, starts['diagonal'])
    assert best['objective'] >= diagonal_start - 1e-9 * max(1., diagonal_start)
    if len(gradients) == 1:
        exact = max(objective(matrix, starts[name])
                    for name in ('signed_positive', 'signed_negative'))
        np.testing.assert_allclose(best['objective'], exact, rtol=1e-10, atol=1e-10)
    return {'deleted': [ids[i] for i in indices], 'objective': independent,
            'diagonal_contribution': float(np.diag(matrix)[indices].sum()),
            'diagonal_start_full_objective': diagonal_start, 'winning_start': winner,
            'starts': runs}
