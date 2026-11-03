import unittest

import numpy as np
import torch

from gates import scale_inputs


class GateTests(unittest.TestCase):
    def inputs(self):
        return (torch.ones(1, 2), torch.ones(1, 2),
                torch.tensor([[[1., 2.], [3., 4.], [5., 6.]]]),
                torch.ones(1, 3, 2), 2*torch.ones(1, 3, 2),
                torch.tensor([[False, False, True]]))

    def test_all_one_identity_and_unchanged_query_and_mask(self):
        args = self.inputs()
        actual = scale_inputs(args, np.array([[7, 8, 0]]), {7: 0, 8: 1}, torch.ones(2))
        for expected, observed in zip(args, actual):
            torch.testing.assert_close(expected, observed, atol=0, rtol=0)

    def test_shared_event_gate_accumulates_all_token_gradients(self):
        gates = torch.tensor([1.], requires_grad=True)
        args = self.inputs()
        actual = scale_inputs(args, np.array([[7, 7, 0]]), {7: 0}, gates)
        value = sum(x.sum() for x in actual[2:5])
        gradient = torch.autograd.grad(value, gates)[0]
        # Two occurrences: node features sum to 10; time to 4; edge to 8.
        torch.testing.assert_close(gradient, torch.tensor([22.]))

    def test_zero_gate_changes_token_not_padding_or_attention_mask(self):
        args = self.inputs()
        actual = scale_inputs(args, np.array([[7, 8, 0]]), {7: 0, 8: 1}, torch.tensor([0., 1.]))
        for token in actual[2:5]:
            torch.testing.assert_close(token[:, 0], torch.zeros_like(token[:, 0]))
        for original, changed in zip(args[2:5], actual[2:5]):
            torch.testing.assert_close(changed[:, 2], original[:, 2])
        self.assertIs(actual[-1], args[-1])


if __name__ == "__main__":
    unittest.main()
