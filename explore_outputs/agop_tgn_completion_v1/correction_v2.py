"""Freeze q/k derivatives in all native fully masked finite float32 rows.

Unlike v1, include nonzero1024-wide rounding bins and ties within them. This
is a documented local finite-precision derivative convention, with all native
forward values retained and tested; it is not the real-arithmetic derivative
of the mask-plus-dot-product expression.
"""
import numpy as np
import torch
from correction import SaturatedMaskGradient, CorrectedGates, CorrectedHost, TGNMessageGates


class FullMaskGradient(SaturatedMaskGradient):
    def apply(self,*args,**kwargs):
        output=self.original(*args,**kwargs)
        if len(args)>=3:
            mask=args[0]
            if mask.ndim==3 and mask.dtype==torch.float32 and output.shape==mask.shape:
                fully_masked=(mask < -1e9).all(dim=-1,keepdim=True)
                constant=(mask==mask[...,:1]).all(dim=-1,keepdim=True)
                frozen=fully_masked & constant
                self.calls+=1; self.masked_rows+=int(fully_masked.sum()); self.saturated_rows+=int(frozen.sum())
                output=torch.where(frozen,output.detach(),output)
        return output


class FullMaskGates(CorrectedGates):
    def gradient(self,gates):
        original=self.value(gates); self.native_checks+=1
        with FullMaskGradient() as mode:
            value,gradient=TGNMessageGates.gradient(self,gates)
        error=abs(value-original); self.max_forward_difference=max(self.max_forward_difference,error)
        if error!=0: raise RuntimeError('Gradient correction changed native prediction')
        self.corrected_baddbmm_calls+=mode.calls
        self.masked_rows+=mode.masked_rows; self.saturated_rows+=mode.saturated_rows
        if mode.calls==0: raise RuntimeError('Native attention path did not use audited operation')
        return value,gradient


class FullMaskHost(CorrectedHost):
    def gates(self,target,events):
        if self.backbone!='tgn': raise RuntimeError('Correction applies only to TGN')
        return FullMaskGates(self,target,events)
