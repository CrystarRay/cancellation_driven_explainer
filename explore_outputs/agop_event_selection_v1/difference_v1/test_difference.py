import unittest

import numpy as np

from compare import distance, greedy, masked_agop, vertices


class DifferenceTests(unittest.TestCase):
    def test_linear_model_has_expected_masked_matrix(self):
        bits = vertices(3)
        coefficients = np.array([2., -3., 0.])
        contexts = np.random.default_rng(1).uniform(.1, .9, (16, 3))
        keep = np.array([1., 0., 1.])
        actual = masked_agop(bits @ coefficients + 7, contexts, keep)
        np.testing.assert_allclose(actual, np.outer(coefficients*keep, coefficients*keep), atol=1e-12)

    def test_removed_gate_chain_rule_in_nonlinear_model(self):
        bits = vertices(2)
        values = bits[:, 0]*bits[:, 1]
        contexts = np.array([[.2, .8], [.7, .4]])
        # Removing either factor makes the function identically zero, including
        # its derivative with respect to the absent event's original gate.
        np.testing.assert_allclose(masked_agop(values, contexts, np.array([0., 1.])), 0, atol=1e-12)

    def test_irrelevant_event_has_zero_difference(self):
        bits = vertices(3)
        contexts = np.full((16, 3), .5)
        full = masked_agop(bits[:, 0], contexts, np.ones(3))
        without_irrelevant = masked_agop(bits[:, 0], contexts, np.array([1., 0., 1.]))
        self.assertEqual(distance(full, without_irrelevant), 0.)

    def test_difference_can_be_indefinite(self):
        full = np.ones((2, 2))
        reduced = np.array([[0., 0.], [0., 1.]])
        eig = np.linalg.eigvalsh(full-reduced)
        self.assertLess(eig[0], 0)
        self.assertGreater(eig[-1], 0)

    def test_greedy_keeps_full_reference(self):
        # Scalar matrices isolate the greedy objective from model estimation.
        # First choose mask 14 (distance 2 from full). Next, mask 10 is
        # closest to the full reference, but mask 12 is closest to mask 14.
        matrices = {15: np.array([[10.]]), 14: np.array([[8.]]),
                    13: np.array([[5.]]), 11: np.array([[4.]]), 7: np.array([[3.]]),
                    12: np.array([[7.]]), 10: np.array([[10.]]), 6: np.array([[4.]])}
        chosen, trace = greedy(matrices.__getitem__, 4)
        self.assertEqual(chosen[2], 10)
        self.assertEqual(trace[0]["chosen_mask"], 14)


if __name__ == "__main__":
    unittest.main()
