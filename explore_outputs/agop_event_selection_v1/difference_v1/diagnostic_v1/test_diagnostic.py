import unittest

import numpy as np

from diagnose import ranks, row_fraction, spearman, toy_cases


class DiagnosticTests(unittest.TestCase):
    def test_rank_ties_use_average_rank(self):
        np.testing.assert_allclose(ranks([30, 10, 10, 20]), [3, .5, .5, 2])
        self.assertAlmostEqual(spearman([1, 2, 2, 3], [2, 4, 4, 6]), 1.)

    def test_constant_correlations_are_undefined(self):
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(spearman([1, 2, 3], [2, 2, 2]))

    def test_difference_decomposition(self):
        before = np.array([[4., 2.], [2., 3.]])
        after = np.array([[0., 0.], [0., 5.]])
        self.assertAlmostEqual(row_fraction(before, after, 0), 6/7)
        self.assertIsNone(row_fraction(before, before, 0))

    def test_controlled_counterexamples(self):
        examples = toy_cases()  # Includes explicit analytic assertions.
        contextual = examples["context_dependent"]
        self.assertGreater(contextual["scores"][0], contextual["scores"][2])
        self.assertLess(contextual["absolute_effects"][0], contextual["absolute_effects"][2])
        self.assertGreater(examples["opposing_linear"]["top_event_only_output_error"],
                           examples["opposing_linear"]["best_single_event_output_error"])


if __name__ == "__main__":
    unittest.main()
