import torch

from test_exact_cancellation import _setup
from sampling_cliff import cancellation_channels as channels
from sampling_cliff import cancellation_nonlinearity as nonlinear
from sampling_cliff import exact_cancellation as exact
from sampling_cliff.gate_clock import capture_gate
from sampling_cliff.path_direction import local_changes


def _states():
    frozen,probe,events,windows,panel=_setup()
    baseline=capture_gate(frozen,probe,windows[0],probe.crossing_outside_time)
    projected=channels.project(frozen,exact.route_inputs(frozen,baseline,35))
    states=nonlinear.boundary(frozen,projected,projected,7)
    return frozen,states,nonlinear.make_anchor(frozen,states)


def test_freeze_cells_preserve_anchor_and_native_readout():
    frozen,states,anchor=_states()
    for bits in range(8):
        value,_=nonlinear.readout(frozen,states,anchor,bits)
        assert abs(float(value)-anchor['logit'])<1e-6
    changed=[{k:v.clone() for k,v in s.items()} for s in states]
    changed[0]['z']+=.2*torch.arange(states[0]['z'].shape[-1])
    assert abs(float(nonlinear.readout(frozen,changed,anchor,0)[0])-float(nonlinear.readout(frozen,changed,nonlinear.make_anchor(frozen,changed),0)[0]))<1e-6


def test_all_frozen_is_exact_affine_for_large_boundary_changes():
    frozen,states,anchor=_states()
    g=nonlinear.coefficients(frozen,states,anchor)
    torch.manual_seed(74)
    p=[{k:v+torch.randn_like(v)*2 for k,v in s.items()} for s in states]
    c=[{k:v+torch.randn_like(v)*2 for k,v in s.items()} for s in states]
    both=[{k:p[i][k]+c[i][k]-s[k] for k in s} for i,s in enumerate(states)]
    effects=[]
    for changed in (p,c,both):
        effect=anchor['logit']-float(nonlinear.readout(frozen,changed,anchor,7)[0])
        assert abs(effect-nonlinear.projection(g,states,changed))<2e-6
        effects.append(effect)
    assert abs(effects[2]-effects[0]-effects[1])<2e-6
    assert sum(float(x.abs().sum()) for x in g)>0


def test_fixed_relu_is_a_gate_not_a_frozen_output_or_fresh_relu():
    frozen,states,anchor=_states()
    merger=frozen.model.attn_model_list[-1].merger
    active=torch.nonzero(anchor['sides'][0]['merger_gate'][0],as_tuple=True)[0]
    assert len(active)>0
    unit=int(active[0])
    width=states[0]['root'].shape[-1]
    weight=merger.fc1.weight[unit,-width:]
    changed=[{k:v.clone() for k,v in s.items()} for s in states]
    shift=-(anchor['sides'][0]['merger_pre'][0,unit]+1)*weight/weight.square().sum()
    changed[0]['root']+=shift
    seen=[]
    handle=merger.fc2.register_forward_pre_hook(lambda _m,args:seen.append(args[0].detach().clone()))
    try:
        nonlinear.readout(frozen,changed,anchor,2)
        assert seen[0][0,unit]<-.99
        seen.clear()
        nonlinear.readout(frozen,changed,anchor,0)
        assert seen[0][0,unit]==0
    finally:handle.remove()


def test_full_case_native_hooks_prior_and_affine_proof_all_match():
    frozen,probe,events,windows,panel=_setup()
    plan=exact.plan_case(frozen,events,probe,windows,panel)
    prior=channels.evaluate_case(frozen,plan)
    actual=nonlinear.evaluate_case(frozen,plan,prior)
    assert max(actual['maximum_errors'].values())<1e-5
    for context in ('old','new'):
        for row in actual['contexts'][context].values():
            assert len(row['modes'])==2
            for mode in row['modes'].values():assert len(mode['cells'])==8
    layer=frozen.model.attn_model_list[-1]
    assert not layer.multi_head_target.layer_norm._forward_hooks
    assert not layer.merger.act._forward_hooks
    assert not frozen.model.affinity_score.act._forward_hooks
    assert frozen.model.ngh_finder is frozen.neighbor_finder
