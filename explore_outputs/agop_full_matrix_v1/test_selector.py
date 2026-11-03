"""Controlled checks of joint scoring, cancellation and optimizer algebra."""
import itertools
import unittest
import numpy as np
from selector import objective, select, swap_gains


class SelectorTests(unittest.TestCase):
    def test_alignment_changes_selection(self):
        g = np.array([[3., -2.9, 2.8]])
        result = select(g, 2, [1, 2, 3])
        self.assertEqual(result['deleted'], [1, 3])
        self.assertAlmostEqual(result['objective'], 5.8 ** 2)
        self.assertAlmostEqual(result['diagonal_start_full_objective'], .1 ** 2)

    def test_swap_formula_and_gradient_sum(self):
        rng = np.random.default_rng(20261027)
        for n in (4, 7, 11):
            gs = rng.normal(size=(16, n))
            matrix = gs.T @ gs / 16
            chosen = list(range(n // 2))
            inside, outside, gains = swap_gains(matrix, chosen)
            for r, removed in enumerate(inside):
                for c, added in enumerate(outside):
                    replacement = sorted((set(chosen) - {removed}) | {added})
                    expected = objective(matrix, replacement) - objective(matrix, chosen)
                    self.assertAlmostEqual(gains[r, c], expected, places=11)
            result = select(gs, n // 2, list(range(n)))
            np.testing.assert_allclose(result['objective'],
                                       np.mean(gs[:, result['deleted']].sum(1) ** 2))

    def test_rank_one_matches_exhaustive_optimum(self):
        rng = np.random.default_rng(20261027)
        for _ in range(30):
            g = rng.normal(size=8)
            for count in (1, 3, 7, 8):
                exact = max(g[list(s)].sum() ** 2
                            for s in itertools.combinations(range(8), count))
                self.assertAlmostEqual(select(g[None, :], count, list(range(8)))['objective'],
                                       exact, places=10)

    def test_zero_and_diagonal_ties(self):
        ids = [10, 20, 30, 40]
        self.assertEqual(select(np.zeros((16, 4)), 2, ids)['deleted'], ids[:2])
        self.assertEqual(select(np.diag([4., 3., 2., 1.]), 2, ids)['deleted'], ids[:2])


if __name__ == '__main__':
    unittest.main()
