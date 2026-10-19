import numpy as np
import torch

from test_exact_cancellation import _setup
from sampling_cliff import cancellation_channels as channels
from sampling_cliff import exact_cancellation as exact
from sampling_cliff.gate_clock import capture_gate
from sampling_cliff.path_direction import local_changes


def test_top_channel_all_on_and_zero_match_native_even_with_all_masked_side():
    frozen,probe,events,windows,panel=_setup()
    baseline=capture_gate(frozen,probe,windows[0],probe.crossing_outside_time)
    delta=local_changes(frozen,baseline,[35])[35]
    reference=channels.project(frozen,exact.route_inputs(frozen,baseline,35))
    inputs=exact.route_inputs(frozen,baseline,35,delta)
    changed=channels.project(frozen,inputs)
    assert abs(channels.channel_score(frozen,reference,changed,7)-exact.score_inputs(frozen,inputs))<1e-6
    assert abs(channels.channel_score(frozen,reference,changed,0)-exact.score_inputs(frozen,exact.route_inputs(frozen,baseline,35)))<1e-6
    # Preserve the vendor's all-masked behavior and check head mass explicitly.
    empty=exact.route_inputs(frozen,baseline,35)
    for state in empty:
        state['mask'][:]=True
    projected=channels.project(frozen,empty)
    for side in projected:
        torch.testing.assert_close(side['alpha'],torch.full_like(side['alpha'],1/frozen.num_neighbors))
    assert abs(channels.channel_score(frozen,projected,projected,7)-exact.score_inputs(frozen,empty))<1e-6


def test_top_channel_native_hooks_match_every_cell_and_physical_group():
    frozen,probe,events,windows,panel=_setup()
    baseline=capture_gate(frozen,probe,windows[0],probe.crossing_outside_time)
    delta=local_changes(frozen,baseline,[35])[35]
    paths=exact.physical_paths(baseline,35,delta)
    ref=channels.project(frozen,exact.route_inputs(frozen,baseline,35))
    for changes in (delta,exact.packet_partition(delta,paths,paths[0]['name']),
                    exact.packet_partition(delta,paths,paths[0]['name'],True)):
        inputs=exact.route_inputs(frozen,baseline,35,changes)
        alt=channels.project(frozen,inputs)
        for bits in range(8):
            native=channels.native_score(frozen,probe,windows[0],baseline,35,inputs,ref,bits)
            replay=channels.channel_score(frozen,ref,alt,bits)
            assert abs(native-replay)<1e-6
    assert frozen.model.ngh_finder is frozen.neighbor_finder
    assert not frozen.model.attn_model_list[-1]._forward_pre_hooks
    assert not frozen.model.attn_model_list[-1].multi_head_target.attention._forward_hooks


def test_attention_value_and_root_switches_are_independent():
    frozen,probe,events,windows,panel=_setup()
    baseline=capture_gate(frozen,probe,windows[0],probe.crossing_outside_time)
    ref=channels.project(frozen,exact.route_inputs(frozen,baseline))
    altered=[{k:v.clone() for k,v in side.items()} for side in ref]
    altered[0]['root']+=.7
    altered[0]['query'][:,:,:4]+=.7
    # Root bypass changes must have zero effect when R=off, even when W/V are on.
    for bits in range(4):
        assert channels.channel_score(frozen,ref,altered,bits)==channels.channel_score(frozen,ref,ref,bits)
    altered=[{k:v.clone() for k,v in side.items()} for side in ref]
    altered[0]['alpha']=torch.roll(altered[0]['alpha'],1,-1)
    for bits in (0,2,4,6):
        assert channels.channel_score(frozen,ref,altered,bits)==channels.channel_score(frozen,ref,ref,bits)
    altered=[{k:v.clone() for k,v in side.items()} for side in ref]
    altered[0]['value']+=.7
    for bits in (0,1,4,5):
        assert channels.channel_score(frozen,ref,altered,bits)==channels.channel_score(frozen,ref,ref,bits)


def test_factorial_inversion_recovers_nonlinear_two_and_three_way_terms():
    expected={1:.1,2:-.2,3:.3,4:.4,5:-.5,6:.6,7:-.7}
    values={str(b):2.+sum(v for k,v in expected.items() if k&b==k) for b in range(8)}
    actual=channels.factorial(values)
    for key,value in expected.items():
        assert np.isclose(actual[str(key)],value)
