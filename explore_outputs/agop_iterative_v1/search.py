"""Feature-space AGOP selection with native replay supplied by the caller."""
import itertools
import math

import numpy as np


def choices(n, keep):
    return [sum(1 << i for i in subset)
            for subset in itertools.combinations(range(n), keep)]


def bits(mask, n):
    return np.array([(mask >> i) & 1 for i in range(n)], dtype=float)


def rank_masks(scores, masks, n):
    # Preserve the original selector's event-index tie breaking.
    return sorted(masks, key=lambda m: (float(scores[m]),
                                       tuple(np.flatnonzero(bits(m, n)))))


def proposals(scores, masks, n, visited=(), budget=8):
    ordered = rank_masks(scores, masks, n)
    available = [m for m in ordered if m not in visited]
    if not available:
        return []
    best = available[0]
    return [best] + [m for m in available if (m ^ best).bit_count() == 2][:budget - 1]


def local_predictions(center, masks, n, feature):
    """Measure removals AND reinsertions, without shrinking the candidate pool."""
    origin = feature(center)
    b = bits(center, n)
    toggles = np.stack([feature(center ^ (1 << i)) - origin for i in range(n)])
    # A retained bit's toggle removes an event; an absent bit's toggle adds it.
    changes = toggles * (1 - 2 * b)[:, None]
    return np.stack([origin + (bits(m, n) - b) @ changes for m in masks])


def surrogate_scores(predicted, fitted, reference):
    x, y, gradients = fitted
    residuals = y[:, None] + np.einsum(
        'cd,csd->cs', gradients, predicted[None, :, :] - x[:, None, :]) - reference
    return np.mean(residuals ** 2, axis=0)


def expected_random(errors, budget):
    """Exact expected best of distinct, uniformly sampled subsets."""
    values = np.sort(np.asarray(errors, dtype=float))
    k = min(int(budget), len(values))
    if k < 1:
        raise ValueError('random search needs at least one replay')
    weights = [math.comb(len(values) - r - 1, k - 1) / math.comb(len(values), k)
               for r in range(len(values) - k + 1)]
    return float(np.array(weights) @ values[:len(weights)])


def iterate(n, keep, rounds, context_bits, feature, fit, evaluate, reference,
            refresh=True, snapshot=None):
    """The full-history reference stays fixed through every relinearization.

    fit(contexts) returns feature vectors, logits and logit/feature gradients.
    evaluate(mask) is permitted only for proposals; it returns probability error.
    Mapping/calibration replays are separate calls through feature/fit.
    """
    masks = choices(n, keep)
    center = (1 << n) - 1
    incumbent = None
    best_error = float('inf')
    visited = set()
    initial_fit = None
    initial_contexts = None
    fits = {}
    records = []
    for iteration in range(rounds):
        previous = incumbent
        predicted = local_predictions(center, masks, n, feature)
        contexts = [center] + [center ^ (1 << i) for i in context_bits]
        if initial_fit is None or refresh:
            if center not in fits:
                fits[center] = fit(contexts)
            fitted = fits[center]
            if initial_fit is None:
                initial_fit = fitted
                initial_contexts = contexts
        else:
            fitted = initial_fit
        values = surrogate_scores(predicted, fitted, reference)
        scores = dict(zip(masks, values))
        probes = proposals(scores, masks, n, visited)
        if not probes:
            break
        observations = {m: float(evaluate(m)) for m in probes}
        visited.update(probes)
        candidates = list(observations.items())
        if incumbent is not None:
            candidates.append((incumbent, best_error))
        winner, error = min(candidates, key=lambda p: (p[1], p[0]))
        # Do not move the fitting center on an exact tie.
        if incumbent is None or error < best_error:
            incumbent, best_error = winner, error
        record = dict(round=iteration + 1, center=center,
                      fit_contexts=contexts if refresh else initial_contexts,
                      initial=rank_masks(scores, masks, n)[0],
                      probes=probes, errors=observations, scores=scores,
                      best_mask=incumbent, best_error=best_error,
                      accepted=incumbent != previous,
                      search_replays=len(visited), fitted_centers=len(fits))
        if snapshot is not None:
            record.update(snapshot(iteration + 1, center, fitted))
        records.append(record)
        center = incumbent
    return records
