import itertools
import unittest

import numpy as np

from search import choices, expected_random, iterate, local_predictions, surrogate_scores


class SearchTests(unittest.TestCase):
    def test_random_expectation_matches_exhaustive_sampling(self):
        errors = np.array([0.7, 0.2, 0.1, 0.9, 0.4])
        for k in range(1, 6):
            brute = np.mean([min(s) for s in itertools.combinations(errors, k)])
            self.assertAlmostEqual(expected_random(errors, k), brute)
        self.assertEqual(expected_random(errors, 99), 0.1)

    def test_local_mapping_can_reinsert_removed_events(self):
        vectors = np.array([[1., 2.], [-3., 4.], [5., -6.], [2., 8.]])
        def feature(mask):
            return sum((vectors[i] for i in range(4) if mask & (1 << i)), np.zeros(2))
        masks = choices(4, 2)
        for center in (15, 3, 12):
            np.testing.assert_allclose(local_predictions(center, masks, 4, feature),
                                       np.stack([feature(m) for m in masks]))

    def test_quadratic_score_is_full_agop_plus_affine_terms(self):
        x = np.array([[1., 3.], [2., -1.]])
        g = np.array([[2., -4.], [1., 3.]])
        y = np.array([2., 5.])
        candidates = np.array([[3., 4.], [-1., 2.]])
        offsets = y - np.sum(g * x, axis=1) - 7.
        metric = g.T @ g / 2
        explicit = [v @ metric @ v + 2 * np.mean(offsets[:, None] * g, axis=0) @ v
                    + np.mean(offsets ** 2) for v in candidates]
        np.testing.assert_allclose(surrogate_scores(candidates, (x, y, g), 7.), explicit)

    def test_refit_uses_replayed_centers_and_keeps_best(self):
        # Nonlinear feature objective with changing derivatives; no outcome table
        # is exposed to the selector. Track every permitted evaluation.
        fit_contexts, evaluated = [], []
        def feature(mask):
            return np.array([sum((i + 1) ** 2 for i in range(8) if mask & (1 << i)) / 10.])
        def fit(contexts):
            fit_contexts.append(contexts)
            x = np.stack([feature(m) for m in contexts])
            return x, (x[:, 0] - 4.) ** 2, 2 * (x - 4.)
        def evaluate(mask):
            evaluated.append(mask)
            return abs((feature(mask)[0] - 4.) ** 2 - 1.)
        records = iterate(8, 3, 4, [0, 2, 4, 6], feature, fit, evaluate, 1.)
        self.assertGreater(len(fit_contexts), 1)
        self.assertEqual(fit_contexts[1][0], records[0]['best_mask'])
        self.assertEqual(len(set(evaluated)), len(evaluated))
        self.assertLessEqual(len(evaluated), 32)
        self.assertTrue(all(m.bit_count() == 3 for m in evaluated))
        self.assertTrue(all(b['best_error'] <= a['best_error'] for a, b in zip(records, records[1:])))
        fit_contexts.clear()
        iterate(8, 3, 4, [0, 2, 4, 6], feature, fit, evaluate, 1., refresh=False)
        self.assertEqual(len(fit_contexts), 1)


if __name__ == '__main__':
    unittest.main()
