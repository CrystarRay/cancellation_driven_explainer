import numpy as np

from test_exact_cancellation import _setup
from sampling_cliff import cancellation_channels as channels
from sampling_cliff import cancellation_geometry as geometry
from sampling_cliff import cancellation_nonlinearity as nonlinear
from sampling_cliff import exact_cancellation as exact


def test_history_direction_can_cause_opposition_with_identical_readouts():
    w=np.array([[1.,0.],[1.,0.]])
    d=np.array([[1.,0.],[-1.,.1]])
    cells=geometry.unify_directions(w,d,0)
    assert np.prod(cells['actual']['terms'])<0
    assert np.prod(cells['same_history_direction']['terms'])>0
    assert np.prod(cells['same_readout_direction']['terms'])<0
    assert np.prod(cells['both_same']['terms'])>0


def test_readout_direction_can_cause_opposition_with_identical_history_changes():
    w=np.array([[1.,0.],[-1.,.1]])
    d=np.array([[1.,0.],[1.,0.]])
    cells=geometry.unify_directions(w,d,0)
    assert np.prod(cells['actual']['terms'])<0
    assert np.prod(cells['same_history_direction']['terms'])<0
    assert np.prod(cells['same_readout_direction']['terms'])>0
    assert np.prod(cells['both_same']['terms'])>0


def test_householder_realization_preserves_norms_focal_effect_and_dot_products():
    w=np.array([[1.,2.,3.],[-1.,-2.,-3.],[0.,0.,0.],[2.,1.,-3.]])
    d=np.array([[2.,-1.,.5],[1.,1.,1.],[.1,.2,.3],[0.,0.,0.]])
    cells=geometry.unify_directions(w,d,0)
    for cell in cells.values():
        assert geometry.norm_error(w,cell['weights'])<1e-12
        assert geometry.norm_error(d,cell['deltas'])<1e-12
        assert geometry.norm_error(d,cell['realized'])<1e-12
        np.testing.assert_allclose(np.einsum('ij,ij->i',w,cell['realized']),cell['terms'],atol=1e-12,rtol=0)
        assert abs(cell['terms'][0]-w[0]@d[0])<1e-12
    assert not geometry.record(0,cells['both_same']['terms'],0,True)['sign_opposition']


def test_undefined_donor_is_not_replaced_and_common_space_rotation_is_invariant():
    w=np.array([[1.,0.],[0.,0.]])
    d=np.array([[0.,1.],[1.,0.]])
    assert geometry.unify_directions(w,d,None) is None
    assert geometry.unify_directions(w,d,1) is None
    rng=np.random.default_rng(81)
    w,d=rng.normal(size=(5,8)),rng.normal(size=(5,8))
    q=np.linalg.qr(rng.normal(size=(8,8)))[0]
    original=geometry.unify_directions(w,d,0)
    rotated=geometry.unify_directions(w@q,d@q,0)
    for arm in geometry.ARMS:
        np.testing.assert_allclose(original[arm]['terms'],rotated[arm]['terms'],atol=1e-12,rtol=0)


def test_alternate_donor_uses_old_norm_and_stability_not_route_effects():
    old=[{'name':name,'group':1,'row':i,'delta_norm':norm} for i,(name,norm) in enumerate([('p',100.),('missing',90.),('q',2.),('r',1.)])]
    plan={'events':{'35':{'focal_name':'p','paths':old,'new_paths':[{'name':n} for n in ('p','q','r')]}}}
    assert geometry.alternate_donor(plan,35)=='q'
    plan['events']['35']['new_paths']=[{'name':'p'}]
    assert geometry.alternate_donor(plan,35) is None


def test_shared_hidden_coefficients_and_all_four_native_realizations_match_prior():
    frozen,probe,events,windows,panel=_setup()
    plan=exact.plan_case(frozen,events,probe,windows,panel)
    prior_channels=channels.evaluate_case(frozen,plan)
    prior=nonlinear.evaluate_case(frozen,plan,prior_channels)
    store={'weights':[],'deltas':[]}
    result=geometry.evaluate_case(frozen,plan,prior,store)
    assert max(result['maximum_errors'].values())<1e-5
    assert len(store['weights'])==len(store['deltas'])>0
    for context in ('old','new'):
        for row in result['contexts'][context].values():
            for donor in row['donors'].values():
                if donor['defined']:
                    assert len(donor['cells'])==4
                    assert not donor['cells']['both_same']['qualified']
    assert frozen.model.ngh_finder is frozen.neighbor_finder
