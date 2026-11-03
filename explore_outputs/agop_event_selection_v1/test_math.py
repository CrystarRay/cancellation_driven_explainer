"""Analytic checks for the estimator's scientific semantics."""
import unittest

import numpy as np

from experiment import choose, expectation_gradient, vertices


class MultilinearTests(unittest.TestCase):
    def test_known_polynomial_at_interior_and_vertices(self):
        bits = vertices(3)
        # E[f(B)] = 2 + 3m0 - 4m1 + 5m0*m2 - 2m0*m1*m2.
        values = (2 + 3*bits[:, 0] - 4*bits[:, 1]
                  + 5*bits[:, 0]*bits[:, 2] - 2*bits.prod(axis=1))
        m = np.vstack([bits, [.2, .7, .8]])
        expected = np.column_stack([3 + 5*m[:, 2] - 2*m[:, 1]*m[:, 2],
                                    -4 - 2*m[:, 0]*m[:, 2],
                                    5*m[:, 0] - 2*m[:, 0]*m[:, 1]])
        np.testing.assert_allclose(expectation_gradient(values, m), expected, atol=1e-12)

    def test_joint_selector_preserves_signed_cancellation(self):
        bits = vertices(3)
        grad = np.array([5., -5., 4.])
        # Keeping event 2 deletes events 0 and 1, whose linear effects cancel.
        self.assertEqual(choose(np.outer(grad, grad), bits, 1), 4)
        # The diagonal cannot represent cancellation and retains magnitude 5.
        self.assertEqual(choose(np.diag(grad**2), bits, 1), 1)

    def test_diagonal_search_matches_top_sensitivity(self):
        bits = vertices(4)
        self.assertEqual(choose(np.diag([9., 1., 4., 16.]), bits, 2), 9)

    def test_single_context_agop_is_rank_one(self):
        grad = np.array([1., -2., 3., 4.])
        eig = np.linalg.eigvalsh(np.outer(grad, grad))
        self.assertEqual(int((eig > 1e-10).sum()), 1)


if __name__ == "__main__":
    unittest.main()
