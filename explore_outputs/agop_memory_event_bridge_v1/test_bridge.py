import unittest
import numpy as np
from bridge import all_removed, choose, memory_modes, scores


class BridgeTests(unittest.TestCase):
    def test_weak_gram_modes_stay_orthonormal(self):
        rng = np.random.default_rng(77)
        left = np.linalg.qr(rng.normal(size=(16, 16)))[0]
        right = np.linalg.qr(rng.normal(size=(200, 16)))[0]
        singular = np.geomspace(1., 1e-7, 16)
        g = (left * singular) @ right.T
        u, _ = memory_modes(g, 8)
        np.testing.assert_allclose(u.T @ u, np.eye(8), atol=1e-12)
        np.testing.assert_allclose(g @ u @ u.T, g @ right[:, :8] @ right[:, :8].T, atol=1e-10)

    def test_gram_matches_dense_agop(self):
        g = np.random.default_rng(123).normal(size=(16, 12))
        u, values = memory_modes(g, 8)
        dense_values, dense_u = np.linalg.eigh(g.T @ g / len(g))
        np.testing.assert_allclose(values[:8], dense_values[::-1][:8], atol=1e-12)
        np.testing.assert_allclose(u @ u.T, dense_u[:, -8:] @ dense_u[:, -8:].T, atol=1e-12)

    def test_joint_selection_preserves_cancellation(self):
        # Removing opposite effects together can preserve the prediction.
        g = np.ones((16, 1))
        delta = np.array([10., -10., 2., 3., 4., 5., 6., 7.])[:, None]
        result, _, _ = scores(g, delta, np.zeros(8))
        mask = choose(result['agop_rank8'], 6, list(range(8)))
        self.assertEqual(mask, 3)
        self.assertEqual(result['agop_rank8'][mask], 0.)
        removed = all_removed()
        expected = np.mean((removed @ delta @ g.T) ** 2, axis=1)
        np.testing.assert_allclose(result['agop_full'], expected)

    def test_direct_readout_and_memory_can_cancel(self):
        g = np.ones((16, 3))
        delta = np.zeros((8, 3))
        delta[0, 0] = 2.
        direct = np.zeros(8)
        direct[0] = -2.
        result, _, _ = scores(g, delta, direct)
        self.assertAlmostEqual(result['agop_full'][1], 0.)
        self.assertAlmostEqual(result['memory_diagonal'][1], 8.)


if __name__ == '__main__':
    unittest.main()
