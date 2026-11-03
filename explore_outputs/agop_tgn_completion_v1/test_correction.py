import unittest
import torch
from correction import SaturatedMaskGradient


class CorrectionTests(unittest.TestCase):
    def calculate(self,mask,corrected):
        q=torch.tensor([[[.5]]],requires_grad=True)
        k=torch.tensor([[[.2,.5,.8]]],requires_grad=True)
        v=torch.tensor([[[1.],[3.],[6.]]],requires_grad=True)
        def forward():
            logits=torch.baddbmm(mask,q,k)
            return (torch.softmax(logits,-1)@v).sum()
        if corrected:
            with SaturatedMaskGradient(): y=forward()
        else: y=forward()
        return y.detach(),torch.autograd.grad(y,(q,k,v))

    def test_saturated_row_value_derivative_and_identity(self):
        mask=torch.full((1,1,3),-1e10)
        original,grads=self.calculate(mask,False)
        changed,fixed=self.calculate(mask,True)
        self.assertTrue(torch.equal(original,changed))
        self.assertGreater(float(abs(grads[0]).max()),.01)
        self.assertEqual(float(abs(fixed[0]).max()),0.)
        self.assertEqual(float(abs(fixed[1]).max()),0.)
        torch.testing.assert_close(fixed[2],torch.full((1,3,1),1/3))
        # In native float32 arithmetic small q perturbations produce NO change.
        for step in (.001,.0001):
            values=[]
            for sign in (-1,1):
                q=torch.tensor([[[.5+sign*step]]]); k=torch.tensor([[[.2,.5,.8]]])
                values.append((torch.softmax(torch.baddbmm(mask,q,k),-1)@torch.tensor([[[1.],[3.],[6.]]])).sum())
            self.assertEqual(float(values[1]-values[0]),0.)

    def test_unmasked_and_partially_masked_rows_unchanged(self):
        for mask in (torch.zeros(1,1,3),torch.tensor([[[-1e10,0.,0.]]])):
            a,g=self.calculate(mask,False); b,h=self.calculate(mask,True)
            self.assertTrue(torch.equal(a,b))
            for x,y in zip(g,h): torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_wrapper_restored_after_error(self):
        original=torch.baddbmm
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with SaturatedMaskGradient(): raise RuntimeError('intentional')
        self.assertIs(torch.baddbmm,original)


if __name__=='__main__': unittest.main()
