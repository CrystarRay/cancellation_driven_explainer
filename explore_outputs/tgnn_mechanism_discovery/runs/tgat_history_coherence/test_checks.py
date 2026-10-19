from pathlib import Path
import importlib.util
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'tests'))
from test_exact_cancellation import _setup
from sampling_cliff import exact_cancellation as exact
spec=importlib.util.spec_from_file_location('coherence_experiment',Path(__file__).with_name('experiment.py'))
experiment=importlib.util.module_from_spec(spec);spec.loader.exec_module(experiment)


def test_one_score_has_fixed_direction_balance_and_common_rotation_invariance():
    assert experiment.geometry([1.,0.],[1.,0.])['score']==1
    assert experiment.geometry([1.,0.],[-1.,0.])['score']==0
    assert experiment.geometry([1.,0.],[0.,1.])['score']==0
    assert experiment.geometry([0.,0.],[0.,0.])['score']==0
    assert experiment.geometry([1.,0.],[2.,0.])['score']==.8
    rng=np.random.default_rng(15);q=np.linalg.qr(rng.normal(size=(8,8)))[0]
    a,b=rng.normal(size=(2,8))
    np.testing.assert_allclose(experiment.geometry(a,b)['score'],experiment.geometry(a@q,b@q)['score'],atol=1e-12,rtol=0)


def test_diagnostic_fitting_weights_queries_instead_of_duplicate_events():
    rows=[[{'controls':[0.,1.,2.,3.,.5],'score':0.,'label':False},
           {'controls':[0.,1.,2.,3.,.5],'score':1.,'label':True}],
          [{'controls':[1.,0.,2.,3.,.5],'score':.2,'label':False},
           {'controls':[1.,0.,2.,3.,.5],'score':.8,'label':True}]]
    a=experiment.fit_model(rows,True);b=experiment.fit_model([rows[0]*20,rows[1]],True)
    np.testing.assert_allclose(a['coefficients'],b['coefficients'],atol=1e-12,rtol=0)
    assert a['coefficients'][-1]>0


def test_householder_preserves_every_vector_norm_gram_and_focal_endpoint():
    delta=[torch.tensor([[2.,0.,1.]]),torch.zeros((2,3)),torch.tensor([[1.,0.,0.]]),torch.tensor([[0.,1.,1.],[0.,0.,0.]])]
    paths=[{'group':0,'row':0},{'group':2,'row':0},{'group':3,'row':0}]
    original=np.array([delta[2][0].numpy(),delta[3][0].numpy()])
    changed,errors=experiment.rotated(delta,paths,1,np.array([0.,0.,1.]))
    assert torch.equal(changed[0],delta[0]) and torch.equal(changed[1],delta[1])
    values=np.array([changed[2][0].numpy(),changed[3][0].numpy()])
    np.testing.assert_allclose(original@original.T,values@values.T,atol=1e-6,rtol=0)
    summed=values.sum(0);np.testing.assert_allclose(summed/np.linalg.norm(summed),[0.,0.,1.],atol=1e-6,rtol=0)
    assert errors['gram_relative_error']<1e-10


def test_features_use_local_masks_only_and_rotations_reconstruct_full_native_top():
    frozen,probe,events,windows,panel=_setup()
    original=exact.route_score
    def guard(frozen,baseline,deleted=None,*args,**kwargs):
        assert deleted is None
        return original(frozen,baseline,deleted,*args,**kwargs)
    with patch.object(exact,'route_score',guard):
        plan=exact.plan_case(frozen,events,probe,windows,panel)
        features=experiment.features(frozen,plan)
    assert features['rotation_event'] is not None
    result=experiment.rotation_effects(frozen,features,features['rotation_event'])
    assert result['focal_effect_invariance_error']<=1e-6
    assert result['contexts']['high']['realized_geometry']['score']>=result['contexts']['low']['realized_geometry']['score']
    assert max(r['errors']['native_clamps'] for r in result['contexts'].values())<=1e-5


if __name__=='__main__':
    functions=[v for k,v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for f in functions:f();print('PASS',f.__name__)
    print(len(functions),'dedicated coherence checks passed')
