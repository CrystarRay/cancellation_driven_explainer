from pathlib import Path
import importlib.util
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT/'tests'))
spec=importlib.util.spec_from_file_location('training_origin',Path(__file__).with_name('experiment.py'));e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)


def test_frozen_batches_and_shuffled_labels_preserve_inputs_and_balance():
    frame=pd.DataFrame({'i':np.arange(11),'idx':np.arange(1,12)})
    with patch.object(e,'UPDATES',8),patch.object(e,'BATCH',4):
        a=e.schedule(frame,101);b=e.schedule(frame,101)
    for k in a:assert np.array_equal(a[k],b[k])
    assert sorted(a['positions'][:3][a['positions'][:3]>=0].tolist())==list(range(11))
    for ids,labels,neg in zip(a['positions'],a['shuffled_labels'],a['negative_destinations']):
        n=sum(ids>=0);assert sum(labels[:2*n])==n and np.all(labels[2*n:]==-1)
        assert set(neg[:n])<=set(frame.i)


def test_temporal_split_withholds_nodes_and_later_edges():
    frame=pd.DataFrame({'u':np.tile(np.arange(1,21),5),'i':np.tile(np.arange(21,41),5),'ts':np.arange(100),'idx':np.arange(1,101)})
    train,split=e.split_frame(frame)
    assert max(train.ts)<=split['q70'] and not (set(train.u)|set(train.i))&set(split['withheld_nodes'])
    assert e.split_frame(frame)[1]==split


def test_mechanism_selection_ignores_activation_values_and_fixes_semantic_packet():
    paths=[{'group':0,'row':0,'name':'0/root'},{'group':2,'row':0,'name':'1/root'}]
    plans=[{'probe':{'target':{'event_id':i}},'windows':[[[1],[2]]],'panel':[8,4],
            'events':{str(v):{'paths':paths,'delta_norm':float(v),'eligible':False} for v in (8,4)}} for i in range(40)]
    a=e.select_cases(plans)
    for p in plans:
        for r in p['events'].values():r['delta_norm']=-1e9;r['label']=True
    assert a==e.select_cases(plans) and len(a)==32
    assert all(c['event']==4 and c['focal_name']=='0/root' for c in a)


def test_role_cosine_is_scale_free_and_keeps_undefined_pairs():
    affine={'weights':[[1.,0.],[2.,0.],[-3.,0.]],'paths':[{'group':1},{'group':1},{'group':3}]}
    r=e.role_metrics(affine)
    assert r['cross_same_role']['negative_fraction']==1 and r['within_same_role']['negative_fraction']==0
    affine['weights']=[[0.,0.],[0.,0.],[0.,0.]];assert e.role_metrics(affine)['cross_same_role']['pairs']==0


def test_auc_handles_ties_and_pooled_pair_comparisons():
    assert e.auc([1,0],[.5,.5])==.5 and e.auc([1,0],[1.,0.])==1
    labels=np.array([1,1,0,0]);scores=np.array([.5,.9,.5,.2])
    assert e.auc(labels,scores)==np.mean([(p>n)+.5*(p==n) for p in scores[labels==1] for n in scores[labels==0]])


def test_fixture_new_diagnostic_uses_fixed_focal_and_replays_rotations():
    from test_exact_cancellation import _setup
    frozen,probe,events,windows,panel=_setup()
    spec=importlib.util.spec_from_file_location('coherence',e.BASE/'runs/tgat_history_coherence/experiment.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    from sampling_cliff.gate_clock import capture_gate
    from sampling_cliff.path_direction import local_changes
    from sampling_cliff import exact_cancellation as exact
    old=capture_gate(frozen,probe,windows[0],probe.crossing_outside_time);delta=local_changes(frozen,old,[35])[35];paths=exact.physical_paths(old,35,delta)
    case={'probe':probe.to_dict(),'event':35,'windows':windows[0],'focal_name':paths[0]['name']}
    result=e.diagnostic_case(frozen,case,c)
    assert result['rotation'] is not None and result['rotation']['focal_name']==case['focal_name']
    assert result['rotation']['focal_effect_invariance_error']<=1e-6
    assert e.summarize([result])['rotation_defined']==1


if __name__=='__main__':
    checks=[f for k,f in sorted(globals().items()) if k.startswith('test_') and callable(f)]
    for f in checks:f();print('PASS',f.__name__)
    print(len(checks),'training-origin dedicated checks passed')
