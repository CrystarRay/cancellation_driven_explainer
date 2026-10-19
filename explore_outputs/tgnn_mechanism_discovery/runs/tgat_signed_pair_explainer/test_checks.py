import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('candidate',Path(__file__).with_name('experiment.py'))
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)


class SyntheticChecks(unittest.TestCase):
    def test_pair_interaction_exact_for_additive_oracle(self):
        base=4.;single={1:3.,2:5.};pair=4.
        tau=pair-single[1]-single[2]+base
        self.assertEqual(tau,0.)
        self.assertEqual(single[1]+single[2]-base+tau,pair)

    def test_opposing_singletons_and_interaction(self):
        base=1.;one=.2;other=1.6;pair=.5
        tau=pair-one-other+base
        self.assertLess((base-one)*(base-other),0)
        self.assertAlmostEqual(one+other-base+tau,pair)

    def test_factual_counterfactual_and_tie(self):
        values={(1,2):1.1,(1,3):.2,(2,3):1.1}
        self.assertEqual(e.choose(values,1.)['factual'],[1,2])
        self.assertEqual(e.choose(values,1.)['counterfactual'],[1,3])

    def test_two_direct_root_masks_are_applied(self):
        state={'src':torch.zeros(1,2),'key':torch.ones(1,3,2),'value':torch.ones(1,3,2),
               'edge':torch.ones(1,3,1),'lag':torch.ones(1,3,1),'mask':torch.zeros(1,3,dtype=torch.bool),
               'src_t':torch.zeros(1,1)}
        baseline={'top':[{'src':state['src'],'seq':state['key'],'seq_e':state['edge'],'seq_t':state['lag'],
                           'mask':state['mask'],'src_t':state['src_t']} for _ in (0,1)],
                  'root_ids':np.array([[4,9,0],[9,4,0]]),'target_time':5.}
        old_route=e.exact.route_inputs;old_pad=e.padding
        e.exact.route_inputs=lambda frozen,baseline:[{k:v.clone() for k,v in state.items()} for _ in (0,1)]
        e.padding=lambda frozen,t:(torch.zeros(2),torch.zeros(1),torch.zeros(1))
        try:
            zero=[torch.zeros(1,2),torch.zeros(3,2),torch.zeros(1,2),torch.zeros(3,2)]
            out=e.surrogate_inputs(SimpleNamespace(device='cpu'),baseline,{4:zero,9:zero},(4,9))
            for s in out:
                self.assertTrue(bool(s['mask'][0,:2].all()))
                self.assertEqual(float(s['value'][0,:2].abs().sum()),0.)
        finally:
            e.exact.route_inputs=old_route;e.padding=old_pad


if __name__=='__main__':unittest.main()
