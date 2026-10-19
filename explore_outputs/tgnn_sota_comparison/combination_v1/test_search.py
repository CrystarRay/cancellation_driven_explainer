import itertools
import unittest

import numpy as np

from search import Scores, combination, greedy


class SearchTests(unittest.TestCase):
    def test_pair_escapes_bad_singleton(self):
        def f(x):
            return 3*x[:, 0]+x[:, 1]+x[:, 2]+8*(x[:, 1] & x[:, 2])
        old, _ = greedy(Scores(3, f), 2)
        new, _ = combination(Scores(3, f), 2, width=1)
        self.assertIn(0, old)
        self.assertEqual(new, (1, 2))

    def test_swaps_recover_pruned_state(self):
        # At size2 only (0,1) survives width1. The best size3, (1,2,3),
        # requires removing event0 from the expansion (0,1,2).
        weights = {(0,): 5, (1,): 1, (2,): 1, (3,): 1,
                   (0, 1): 10, (0, 2): 4, (0, 3): 3,
                   (0, 1, 2): 11, (0, 1, 3): 9, (0, 2, 3): 8,
                   (1, 2, 3): 30}
        f = lambda x: np.array([weights.get(tuple(np.flatnonzero(row)), 0) for row in x])
        new, _ = combination(Scores(4, f), 3, width=1)
        self.assertEqual(new, (1, 2, 3))

    def test_additive_matches_exhaustive_at_most_optimum(self):
        weights = np.array([4., -7., 2., 6., -3.])
        scores = Scores(5, lambda x: x @ weights)
        new, _ = combination(scores, 4)
        exhaustive = [s for k in range(5) for s in itertools.combinations(range(5), k)]
        optimum = max(sum(weights[list(s)]) for s in exhaustive)
        self.assertAlmostEqual(scores.values[new], optimum)
        self.assertEqual(new, (0, 2, 3))

    def test_deterministic_ceiling_and_valid_budget(self):
        selected = []
        for _ in range(2):
            score = Scores(8, lambda x: np.sum(x, axis=1), ceiling=20)
            best, audit = combination(score, 3)
            self.assertTrue(audit['score_limit_reached'])
            self.assertLessEqual(len(score.values), 20)
            self.assertLessEqual(len(best), 3)
            self.assertEqual(len(best), len(set(best)))
            selected.append(best)
        self.assertEqual(*selected)


if __name__ == "__main__":
    unittest.main()
