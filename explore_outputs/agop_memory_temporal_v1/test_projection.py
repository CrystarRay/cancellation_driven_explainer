"""Analytic rotation distinguishes late sensitivity from pure amplitude change."""
import unittest
import numpy as np
from run import temporal_bases


class TemporalProjectionTest(unittest.TestCase):
    def test_rotating_sensitive_directions(self):
        # Equal dominant rank-two subspaces, but one early direction becomes silent.
        early = np.diag([3., 2., .1, .05, .01, .005])
        late = np.diag([3., .01, 2., 1., .1, .05])
        g = np.stack([early, early, late, late])
        bases = temporal_bases(g, 2, 7)
        u = bases['h1'][0]
        v = bases['late_residual'][0]
        np.testing.assert_allclose(u @ u.T, np.diag([1, 1, 0, 0, 0, 0]), atol=1e-12)
        np.testing.assert_allclose(v @ v.T, np.diag([0, 0, 1, 1, 0, 0]), atol=1e-12)
        self.assertAlmostEqual(np.sum((late @ v) ** 2), 5.)
        self.assertAlmostEqual(np.sum((early @ v) ** 2), .0125)

    def test_rescaling_does_not_rotate_subspace(self):
        g = np.diag([6., 5., 4., 3., 2., 1.])
        bases = temporal_bases(np.stack([g, .8*g, .6*g, .4*g]), 2, 7)
        u, v = bases['h1'][0], bases['h8'][0]
        np.testing.assert_allclose(u @ u.T, v @ v.T, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
