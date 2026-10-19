from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from test_organization_match import _fixture
from sampling_cliff import exact_cancellation as exact
from sampling_cliff.gate_clock import capture_gate
from sampling_cliff.path_direction import capture, local_changes, top_score
from sampling_cliff.schemas import TargetEvent


def _setup():
    frozen,probe=_fixture()
    probe=replace(probe,target=TargetEvent(probe.target.event_id,1,19,probe.target.timestamp))
    base=frozen.neighbor_finder
    records={}
    for node in range(len(base.off_set_l)-1):
        nodes,ids,times=base.find_before(node,float("inf"))
        for neighbor,event,timestamp in zip(nodes,ids,times):
            records.setdefault(int(event),(node,int(neighbor),float(timestamp),int(event)))
    events=pd.DataFrame([records[key] for key in sorted(records)],columns=["u","i","ts","idx"])
    old=capture(frozen,probe,probe.crossing_outside_time)
    new=capture(frozen,probe,probe.crossing_inside_time)
    windows=[old["root_ids"].tolist(),new["root_ids"].tolist()]
    panel=[35,47]
    return frozen,probe,events,windows,panel


def test_exact_projection_inputs_change_only_selected_history_blocks():
    frozen,probe,events,windows,panel=_setup()
    baseline=capture_gate(frozen,probe,windows[0],probe.crossing_outside_time)
    delta=local_changes(frozen,baseline,[35])[35]
    frozen_inputs=exact.route_inputs(frozen,baseline,35,delta,0)
    for bits in range(8):
        states=exact.route_inputs(frozen,baseline,35,delta,bits)
        for side,state in enumerate(states):
            for name,bit in (("src",1),("key",2),("value",4)):
                if not bits&bit:
                    assert torch.equal(state[name],frozen_inputs[side][name])
            for name in ("edge","lag","mask","src_t"):
                assert torch.equal(state[name],frozen_inputs[side][name])
        assert abs(exact.route_score(frozen,baseline,bits=bits)-baseline["logit"])<1e-6
    masked=capture_gate(frozen,probe,windows[0],probe.crossing_outside_time,35)
    assert abs(exact.route_score(frozen,baseline,35,delta,7)-masked["logit"])<1e-5
    assert abs(exact.route_score(frozen,baseline,35,delta,0)-top_score(frozen,baseline,35)[0])<1e-6


def test_physical_path_count_does_not_double_count_key_and_value():
    frozen,probe,events,windows,panel=_setup()
    baseline=capture_gate(frozen,probe,windows[0],probe.crossing_outside_time)
    deltas=local_changes(frozen,baseline,panel)
    paths=exact.physical_paths(baseline,35,deltas[35])
    assert len(paths)==2
    assert {p["group"] for p in paths}=={1,2}
    selected=exact.packet_partition(deltas[35],paths,paths[0]["name"])
    complement=exact.packet_partition(deltas[35],paths,paths[0]["name"],True)
    for path in paths:
        group,row=path["group"],path["row"]
        torch.testing.assert_close(selected[group][row]+complement[group][row],deltas[35][group][row])
    single=exact.physical_paths(baseline,47,deltas[47])
    assert len(single)==1


def test_physical_cancellation_requires_opposition_and_complete_effect_gain():
    true=exact.cancellation_record(.02,.12,-.08,.02)
    assert true["qualified"] and true["approximately_additive"]
    assert not exact.cancellation_record(0.,.1,.1,0.)["qualified"]
    assert not exact.cancellation_record(.02,.12,-.08,.02,eligible=False)["qualified"]
    false=exact.cancellation_record(.2,.1,.25,.29)
    assert false["opposed_meaningful"] and false["recursive_gain"]>.009
    assert false["total_gain"]<0 and not false["qualified"]


def test_native_hooks_validate_all_projection_and_physical_partitions():
    frozen,probe,events,windows,panel=_setup()
    baseline=capture_gate(frozen,probe,windows[0],probe.crossing_outside_time)
    delta=local_changes(frozen,baseline,[35])[35]
    for bits in range(8):
        inputs=exact.route_inputs(frozen,baseline,35,delta,bits)
        native=exact.native_clamped_score(frozen,probe,windows[0],probe.crossing_outside_time,baseline,35,inputs)
        assert abs(native-exact.score_inputs(frozen,inputs))<1e-5
    paths=exact.physical_paths(baseline,35,delta)
    for complement in (False,True):
        partial=exact.packet_partition(delta,paths,paths[0]["name"],complement)
        inputs=exact.route_inputs(frozen,baseline,35,partial)
        native=exact.native_clamped_score(frozen,probe,windows[0],probe.crossing_outside_time,baseline,35,inputs)
        assert abs(native-exact.score_inputs(frozen,inputs))<1e-5
    assert frozen.model.ngh_finder is frozen.neighbor_finder


def test_preparation_never_uses_full_masked_query_outputs_and_locks_one_stable_path():
    frozen,probe,events,windows,panel=_setup()
    original=exact.route_score
    def guarded(frozen,baseline,deleted=None,*args,**kwargs):
        assert deleted is None
        return original(frozen,baseline,deleted,*args,**kwargs)
    with patch.object(exact,"route_score",guarded):
        planned=exact.plan_case(frozen,events,probe,windows,panel)
    row=planned["events"]["35"]
    stable=[p for p in row["paths"] if p["group"]%2==0 or p["root_event_id"] in
            (set(np.asarray(windows[0]).ravel())&set(np.asarray(windows[1]).ravel()))]
    assert row["focal_name"]==min(stable,key=lambda p:(-p["delta_norm"],p["group"],p["row"]))["name"]
    assert row["eligible"] and 0<=row["overlap"]<=1
    assert any(p["name"]==row["focal_name"] for p in row["new_paths"])
    assert not planned["events"]["47"]["eligible"]


def test_exact_route_case_reconstructs_saved_native_and_frozen_profiles():
    frozen,probe,events,windows,panel=_setup()
    planned=exact.plan_case(frozen,events,probe,windows,panel)
    prior={"full":{},"frozen":{}}
    for gate,window in enumerate(windows):
        baseline=capture_gate(frozen,probe,window,probe.crossing_outside_time)
        key=f"g{gate}/crossing_outside"
        prior["full"][key],prior["frozen"][key]={},{}
        for event in panel:
            masked=capture_gate(frozen,probe,window,probe.crossing_outside_time,event)
            prior["full"][key][str(event)]=baseline["logit"]-masked["logit"]
            prior["frozen"][key][str(event)]=baseline["logit"]-top_score(frozen,baseline,event)[0]
    actual=exact.evaluate_case(frozen,planned,prior)
    assert max(actual["maximum_errors"].values())<1e-5
    for context in ("old","new"):
        assert len(actual["contexts"][context]["35"]["projection_effects"])==8
        assert not actual["contexts"][context]["47"]["physical"]["qualified"]
