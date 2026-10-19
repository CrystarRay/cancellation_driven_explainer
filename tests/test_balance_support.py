from unittest.mock import patch

import numpy as np

from sampling_cliff import balance_support as support
from sampling_cliff import exact_cancellation as exact
from test_exact_cancellation import _setup


def test_support_screening_keeps_fixed_design_and_never_reads_path_outcomes():
    frozen,probe,events,_,_=_setup()
    original=exact.route_score
    def guard(frozen,baseline,deleted=None,*args,**kwargs):
        assert deleted is None
        return original(frozen,baseline,deleted,*args,**kwargs)
    with patch.object(exact,'route_score',guard),patch.object(support.intervention,'measure',side_effect=AssertionError('Effect during screening')):
        record=support.screen_one(frozen,events,probe)
    assert record['probe']==probe.to_dict()
    assert record['intervention_plan'] is None or record['base_plan']['probe']==probe.to_dict()


def test_common_readout_is_same_old_donor_across_contexts_and_preserves_norms():
    paths=[{'name':'p','group':0},{'name':'c','group':3}]
    old={'affine':{'paths':paths,'weights':[[1.,0.],[-1.,0.]],'deltas':[[1.,0.],[1.,0.]]}}
    other={'affine':{'paths':paths,'weights':[[0.,2.],[-3.,0.]],'deltas':[[1.,0.],[1.,0.]]}}
    result=support.common_readout({'old':old,'treatment':other,'control':old},'p')
    assert result['defined'] and result['donor_unit']==[1.,0.]
    assert result['contexts']['old']['normalized_cancellation']==0.
    np.testing.assert_allclose(result['contexts']['treatment']['endpoint_effects'],[2.,3.])
    assert result['contexts']['treatment']['coefficient_norm_error']==0.
    old['affine']['weights'][0]=[0.,0.]
    assert support.common_readout({'old':old},'p')=={'defined':False}


def test_support_score_cancellation_handles_zero_budget_and_signs():
    paths=[{'group':0},{'group':3}]
    assert support.cancellation([0.,0.],paths)['normalized_cancellation']==0
    assert support.cancellation([1.,-1.],paths)['normalized_cancellation']==1
    assert support.cancellation([1.,2.],paths)['normalized_cancellation']==0
