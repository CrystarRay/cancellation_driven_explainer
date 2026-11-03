"""Known observability geometry with cross-node propagation and updates."""
import unittest
import numpy as np
import torch


class RecurrenceTests(unittest.TestCase):
    def test_state_replacement_retains_cross_time_gradient(self):
        # Two nodes, two-dimensional memory, updating different rows each step.
        dtype = torch.float64
        x = torch.tensor([.3, -.4], dtype=dtype, requires_grad=True)
        base = torch.zeros((2, 2), dtype=dtype)
        a = torch.tensor([[.7, .2], [-.1, .8]], dtype=dtype)
        b = torch.tensor([[.3, -.5], [.2, .4]], dtype=dtype)
        c = torch.tensor([.8, -.6], dtype=dtype)
        state = base.index_copy(0, torch.tensor([0]), x[None])
        state = state.index_copy(0, torch.tensor([1]), (b @ state[0])[None])
        state = state.index_copy(0, torch.tensor([0]), (a @ state[1])[None])
        score = c @ state[0]
        gradient = torch.autograd.grad(score, x)[0]
        expected = b.T @ a.T @ c
        torch.testing.assert_close(gradient, expected, atol=1e-14, rtol=0)
        self.assertGreater(float(gradient.norm()), 0.)

    def test_gramian_predicts_finite_response_of_linear_system(self):
        rng = np.random.default_rng(20261031)
        transition = rng.normal(size=(5, 5)) * .1
        readout = rng.normal(size=5)
        gs = np.array([np.linalg.matrix_power(transition, h).T @ readout for h in (1, 2, 4, 8)])
        matrix = gs.T @ gs / len(gs)
        delta = rng.normal(size=5)
        actual = np.mean([(readout @ np.linalg.matrix_power(transition, h) @ delta) ** 2 for h in (1, 2, 4, 8)])
        self.assertAlmostEqual(actual, delta @ matrix @ delta, places=13)

    def test_rotated_signal_with_sign_cancellation(self):
        from geometry import eig, capture, distance
        u, v = np.zeros(172), np.zeros(172)
        u[:2], v[:2] = [1, 1], [1, -1]
        u /= np.sqrt(2)
        v /= np.sqrt(2)
        g = np.array([3 * u, -3 * u, v, -v])
        self.assertEqual(float(np.linalg.norm(g.mean(0))), 0.)
        values, vectors = eig(g)
        self.assertAlmostEqual(float(capture(g, vectors[None, :, :1])[0]), .9, places=12)
        self.assertAlmostEqual(float(capture(g, np.eye(172)[None, :, :1])[0]), .5, places=12)
        self.assertAlmostEqual(float(values.sum()), 5., places=12)
        self.assertLess(distance(vectors[:, :2], np.column_stack((u, v)))['projector_distance'], 1e-7)


if __name__ == '__main__':
    unittest.main()
