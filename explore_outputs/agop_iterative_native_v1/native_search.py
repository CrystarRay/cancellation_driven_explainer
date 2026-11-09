"""Exact full-pool surrogate enumeration without a huge subset-by-feature array."""
import itertools

import numpy as np


def space(n, keep):
    indices = np.array(list(itertools.combinations(range(n), keep)), dtype=int)
    masks = [sum(1 << int(i) for i in row) for row in indices]
    return indices, masks


def score_sets(indices, center, n, feature, fitted):
    x, y, gradients = fitted
    origin = feature(center)
    retained = np.array([(center >> i) & 1 for i in range(n)], dtype=float)
    toggles = np.stack([feature(center ^ (1 << i)) - origin for i in range(n)])
    changes = toggles * (1 - 2 * retained)[:, None]
    responses = gradients @ changes.T
    intercept = y + np.einsum('cd,cd->c', gradients, origin - x) - responses @ retained
    return intercept[:, None] + responses[:, indices].sum(axis=2)


def choose_probes(scores, indices, masks, visited, budget=8):
    # indices already have lexicographic event order; stable sort preserves ties.
    order = np.argsort(scores, kind='stable')
    available = [int(i) for i in order if masks[i] not in visited]
    if not available:
        return []
    best = available[0]
    return [best] + [i for i in available if (masks[i] ^ masks[best]).bit_count() == 2][:budget - 1]


def iterate(replay, reference_logit, indices, masks, refresh=True):
    n = len(replay.case['events'])
    rng = np.random.default_rng(2026110803 + int(replay.case['id']))
    toggles = rng.choice(n, min(4, n), replace=False).tolist()
    center = (1 << n) - 1
    incumbent, incumbent_error = None, float('inf')
    visited, fits, records = set(), {}, []
    first_contexts, initial_fit = None, None
    for iteration in range(1, 5):
        contexts = [center] + [center ^ (1 << i) for i in toggles]
        if initial_fit is None or refresh:
            if center not in fits:
                fits[center] = replay.fit(contexts)
            fitted = fits[center]
            if initial_fit is None:
                initial_fit, first_contexts = fitted, contexts
        else:
            fitted, contexts = initial_fit, first_contexts
        predicted = score_sets(indices, center, n, replay.feature, fitted)
        scores = np.mean((predicted - reference_logit) ** 2, axis=0)
        proposals = choose_probes(scores, indices, masks, visited)
        if not proposals:
            break
        errors = {masks[i]: replay.evaluate(masks[i]) for i in proposals}
        visited.update(errors)
        best, error = min(errors.items(), key=lambda item: (item[1], item[0]))
        previous = incumbent
        if error < incumbent_error:
            incumbent, incumbent_error = best, error
        record = dict(round=iteration, center=center, fit_contexts=contexts,
                      probes=[masks[i] for i in proposals], errors=errors,
                      best_mask=incumbent, best_error=incumbent_error,
                      accepted=previous != incumbent, search_replays=len(visited))
        record.update(replay.snapshot(iteration, center, fitted))
        np.savez_compressed(replay.output / f'scores_{iteration}.npz', scores=scores)
        records.append(record)
        center = incumbent
    return records
