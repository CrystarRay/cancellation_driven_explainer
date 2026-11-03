import unittest

import numpy as np

from explain import captured, decomposition, oriented_eigenpairs


class ProfileTests(unittest.TestCase):
    def test_constant_signed_linear_response(self):
        g = np.tile([2., -1., 0.], (16, 1))
        mean, covariance, matrix = decomposition(g)
        np.testing.assert_allclose(covariance, 0, atol=1e-12)
        np.testing.assert_allclose(matrix, np.outer(mean, mean), atol=1e-12)
        _, vectors = oriented_eigenpairs(matrix, mean)
        self.assertGreater(mean @ vectors[:, 0], 0)
        self.assertAlmostEqual(captured(g, vectors[:, :1]), 1.)

    def test_context_variation_with_zero_mean(self):
        g = np.array([[1., -2.], [-1., 2.]])
        mean, covariance, matrix = decomposition(g)
        np.testing.assert_allclose(mean, 0, atol=1e-12)
        np.testing.assert_allclose(covariance, matrix, atol=1e-12)
        self.assertEqual(captured(g, np.zeros((2, 1))), 0.)

    def test_sign_inversion_preserves_matrix_reverses_response(self):
        g = np.array([[1., -2.], [3., -1.], [2., 2.]])
        mean, covariance, matrix = decomposition(g)
        negative_mean, negative_covariance, negative_matrix = decomposition(-g)
        np.testing.assert_allclose(negative_mean, -mean, atol=1e-12)
        np.testing.assert_allclose(negative_matrix, matrix, atol=1e-12)
        np.testing.assert_allclose(negative_covariance, covariance, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
