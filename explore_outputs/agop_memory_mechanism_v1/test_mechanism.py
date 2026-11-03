import unittest
import numpy as np
import torch
from run import CORNERS, shapley, patch_state


class MechanismTest(unittest.TestCase):
    def test_interaction_and_negative_contributions(self):
        values = np.array([2*a - 3*b + 7*c + 12*a*b*c for a,b,c in CORNERS])
        # The three-way interaction is split equally, preserving negative main effects.
        np.testing.assert_allclose(shapley(values), [6, 1, 11], atol=1e-12)
        additive = np.array([2*a - 3*b + 7*c for a,b,c in CORNERS])
        np.testing.assert_allclose(shapley(additive), [2, -3, 7], atol=1e-12)

    def test_readout_only_change(self):
        values = np.array([4 + 5*c for a,b,c in CORNERS])
        np.testing.assert_allclose(shapley(values), [0, 0, 5], atol=1e-12)

    def test_native_endpoint_identity_and_block_swap(self):
        gen = torch.Generator().manual_seed(11)
        before, after = [torch.randn(7, 5, generator=gen) for _ in range(2)]
        perturbed = [s + .001*torch.randn(7, 5, generator=gen) for s in (before, after)]
        deltas = [p.double()-s.double() for p,s in zip(perturbed, (before, after))]
        for ri, base in enumerate((before, after)):
            self.assertTrue(torch.equal(patch_state(base,*deltas,3,ri,ri),perturbed[ri]))
        mixed = patch_state(after,*deltas,3,0,1)
        self.assertTrue(torch.equal(mixed[:3],perturbed[1][:3]))
        self.assertTrue(torch.equal(mixed[4:],perturbed[1][4:]))
        self.assertTrue(torch.equal(mixed[3],(after[3].double()+deltas[0][3]).float()))


if __name__ == '__main__':
    unittest.main()
