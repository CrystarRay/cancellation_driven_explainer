"""Explicit derivative correction for saturated native TGN mask additions.

Forward outputs stay native. Only fully masked baddbmm rows whose output equals
its finite constant mask exactly stop their q/k derivative. This is a disclosed
finite-precision sensitivity convention, not vanilla native autograd.
"""
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
VALIDATION=HERE.parent/'agop_validation_v1'
sys.path.insert(0,str(VALIDATION))
from hosts import Host, TGNMessageGates

GATE_AUDITS=[]


class SaturatedMaskGradient:
    def __init__(self):
        self.calls=0; self.masked_rows=0; self.saturated_rows=0

    def __enter__(self):
        self.original=torch.baddbmm
        torch.baddbmm=self.apply
        return self

    def __exit__(self,*_):
        torch.baddbmm=self.original

    def apply(self,*args,**kwargs):
        output=self.original(*args,**kwargs)
        if len(args)>=3:
            mask=args[0]
            if mask.ndim==3 and mask.is_floating_point() and output.shape==mask.shape:
                fully_masked=(mask < -1e9).all(dim=-1,keepdim=True)
                constant=(mask==mask[...,:1]).all(dim=-1,keepdim=True)
                erased=(output==mask).all(dim=-1,keepdim=True)
                saturated=fully_masked & constant & erased
                self.calls+=1; self.masked_rows+=int(fully_masked.sum()); self.saturated_rows+=int(saturated.sum())
                # Tensor.where returns exactly the same forward values on both
                # branches, while the selected branch has zero q/k derivative.
                output=torch.where(saturated,output.detach(),output)
        return output


class CorrectedGates(TGNMessageGates):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.native_checks=0; self.max_forward_difference=0.
        self.corrected_baddbmm_calls=0; self.masked_rows=0; self.saturated_rows=0

    def __exit__(self,*args):
        super().__exit__(*args)
        GATE_AUDITS.append({'dataset':self.frozen.dataset,'event_id':self.target.event_id,
            'native_checks':self.native_checks,'max_forward_difference':self.max_forward_difference,
            'corrected_baddbmm_calls':self.corrected_baddbmm_calls,'masked_rows':self.masked_rows,
            'saturated_rows':self.saturated_rows,'forwards':self.forwards,'backwards':self.backwards})

    def gradient(self,gates):
        # Native value is evaluated without the correction on EVERY gradient
        # point, including all48 context samples and all64 IG quadrature points.
        original=self.value(gates); self.native_checks+=1
        with SaturatedMaskGradient() as mode:
            value,gradient=super().gradient(gates)
        error=abs(value-original); self.max_forward_difference=max(self.max_forward_difference,error)
        if error!=0: raise RuntimeError('Gradient correction changed native prediction')
        self.corrected_baddbmm_calls+=mode.calls
        self.masked_rows+=mode.masked_rows; self.saturated_rows+=mode.saturated_rows
        if mode.calls==0: raise RuntimeError('Native attention path did not use the audited operation')
        return value,gradient


class CorrectedHost(Host):
    def gates(self,target,events):
        if self.backbone!='tgn': raise RuntimeError('Correction applies only to TGN')
        return CorrectedGates(self,target,events)
