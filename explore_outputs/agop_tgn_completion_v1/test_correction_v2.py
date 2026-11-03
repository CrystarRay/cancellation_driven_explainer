import unittest
import torch
from correction_v2 import FullMaskGradient


class FullMaskTests(unittest.TestCase):
    def test_nonzero_bins_preserve_values_and_remove_spurious_tie_gradient(self):
        mask=torch.full((1,1,3),-1e10)
        q=torch.tensor([[[1.]]],requires_grad=True)
        k=torch.tensor([[[900.,1000.,-1500.]]],requires_grad=True)
        v=torch.tensor([[[1.],[5.],[9.]]],requires_grad=True)
        native=torch.softmax(torch.baddbmm(mask,q,k),-1)@v
        with FullMaskGradient(): fixed=torch.softmax(torch.baddbmm(mask,q,k),-1)@v
        self.assertTrue(torch.equal(native,fixed))
        grad=torch.autograd.grad(fixed.sum(),(q,k,v))
        self.assertEqual(float(abs(grad[0]).max()),0.)
        self.assertEqual(float(abs(grad[1]).max()),0.)
        torch.testing.assert_close(grad[2],torch.tensor([[[.5],[.5],[0.]]]))
        for step in (.001,.0001):
            a=torch.softmax(torch.baddbmm(mask,q.detach()+step,k.detach()),-1)@v.detach()
            b=torch.softmax(torch.baddbmm(mask,q.detach()-step,k.detach()),-1)@v.detach()
            self.assertTrue(torch.equal(a,b))

    def test_partial_rows_preserve_original_derivatives(self):
        mask=torch.tensor([[[-1e10,0.,0.]]]); q=torch.tensor([[[.5]]],requires_grad=True)
        k=torch.tensor([[[.2,.5,.8]]]); v=torch.tensor([[[1.],[3.],[6.]]])
        native=(torch.softmax(torch.baddbmm(mask,q,k),-1)@v).sum()
        with FullMaskGradient(): fixed=(torch.softmax(torch.baddbmm(mask,q,k),-1)@v).sum()
        self.assertTrue(torch.equal(native,fixed))
        torch.testing.assert_close(torch.autograd.grad(native,q)[0],torch.autograd.grad(fixed,q)[0],atol=0,rtol=0)


if __name__=='__main__': unittest.main()
