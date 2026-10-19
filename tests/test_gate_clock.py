from copy import deepcopy

import numpy as np

from test_organization_match import _fixture
from sampling_cliff.experiment import _condition_times
from sampling_cliff.gate_clock import (GateClockFinder, capture_gate, derive_vectors,
                                      plan_gate_case, sampler_fanout)
from sampling_cliff.path_direction import capture, local_changes, top_score
from sampling_cliff.reversal_oracle import flipped, oracle_case, reverse_summary


def test_forced_gate_is_independent_of_clock_and_consistent_across_depths():
    frozen, probe = _fixture()
    inside = capture(frozen, probe, probe.crossing_inside_time)
    generic = capture_gate(frozen, probe, inside["root_ids"], probe.crossing_outside_time)
    side = 0 if probe.root_side == "source" else 1
    assert probe.retimed_event_id in generic["root_ids"][side]
    assert probe.displaced_event_id not in generic["root_ids"][side]
    for endpoint in (0, 1):
        assert np.array_equal(generic["lower"][endpoint*2]["ids"][0],generic["root_ids"][endpoint])
    row, = np.flatnonzero(generic["root_ids"][side] == probe.retimed_event_id)
    assert generic["lower"][side*2+1]["cutoffs"][row] == float(np.float32(probe.crossing_outside_time))
    assert frozen.model.ngh_finder is frozen.neighbor_finder


def test_gate_masks_after_fixed_selection_and_rejects_future_events():
    frozen, probe = _fixture()
    inside = capture(frozen, probe, probe.crossing_inside_time)
    side = 0 if probe.root_side == "source" else 1
    event = next(int(x) for x in inside["root_ids"][side] if x and x != probe.retimed_event_id)
    finder = GateClockFinder(frozen.neighbor_finder,probe,inside["root_ids"],probe.crossing_outside_time,event)
    _, ids, _ = finder.get_temporal_neighbor([probe.context_node],[probe.target.timestamp],3)
    assert set(ids[0]) == (set(inside["root_ids"][side])-{event})|{0}
    assert probe.displaced_event_id not in ids[0]
    future = inside["root_ids"].copy()
    future[side,0] = probe.target.event_id
    finder = GateClockFinder(frozen.neighbor_finder,probe,future,probe.crossing_outside_time)
    try:
        finder.get_temporal_neighbor([probe.context_node],[probe.target.timestamp],3)
    except RuntimeError as exc:
        assert "invisible/future" in str(exc)
    else:
        raise AssertionError("Forced future event was admitted")


def test_gate_natural_diagonal_matches_native_deletions_and_local_recomposition():
    frozen, probe = _fixture()
    planned = plan_gate_case(frozen,probe)
    assert planned["panel"]
    for name,timestamp in _condition_times(probe).items():
        gate = 0 if name in ("outside_control","crossing_outside") else 1
        baseline = capture_gate(frozen,probe,planned["windows"][gate],timestamp)
        for event in planned["panel"][:2]:
            removed = capture_gate(frozen,probe,planned["windows"][gate],timestamp,event)
            native = capture(frozen,probe,timestamp,deleted=event)
            assert abs(native["logit"]-removed["logit"])<1e-6
            deltas = local_changes(frozen,baseline,[event])[event]
            exact = top_score(frozen,baseline,event,changed=[g["local"]-d for g,d in zip(baseline["lower"],deltas)])[0]
            assert abs(exact-removed["logit"])<1e-5


def test_gate_clock_factorial_separates_generic_replacement_and_recursive_interaction():
    names = ["outside_control","crossing_outside","crossing_inside","inside_control"]
    fixed = {f"g{g}/{n}":{"1":.1+.2*g} for g in (0,1) for n in names}
    pure = derive_vectors(fixed,fixed,[1])
    assert abs(pure["full"]["norms"]["C"]-.2)<1e-12
    assert pure["full"]["norms"]["I"]==0
    assert pure["recursive"]["excess"]==0
    full = deepcopy(fixed)
    for n in names[2:]: full[f"g1/{n}"]["1"] += .03
    result = derive_vectors(full,fixed,[1])
    assert np.isclose(result["recursive"]["excess"],.03)
    assert np.isclose(result["full"]["vectors"]["C"][0],.23)
    assert result["recursive"]["norms"]["outside_control"]==0
    assert result["recursive"]["norms"]["inside_control"]==0


def test_sampler_fanout_uses_event_sets_and_keeps_endpoint_identity():
    state = {"root_ids":np.array([[1],[2]]),"lower":[{}, {"ids":np.array([[4,5]])}, {}, {"ids":np.array([[6,7]])}]}
    states = {f"g{g}/{t}":deepcopy(state) for g in (0,1) for t in ("crossing_outside","crossing_inside")}
    states["g0/crossing_inside"]["lower"][1]["ids"][0] = [5,4]
    states["g1/crossing_inside"]["lower"][1]["ids"][0] = [4,8]
    value = sampler_fanout(states,{1,2})
    assert value["score"]==1 and value["per_gate"]==[0,1]
    assert value["changed_packets"][0]["root_event_id"]==1


def test_oracle_capabilities_are_nested_and_selection_is_outcome_informed():
    candidates = [
        {"index":0,"eligible":True,"events":[{"event_id":10,"original_R":.1,"rebound_R":.05,"shift":-.05,"actual_flip":False,"control_adjusted_shift":.02},
                                               {"event_id":11,"original_R":.02,"rebound_R":-.03,"shift":-.05,"actual_flip":True,"control_adjusted_shift":.02}]},
        {"index":1,"eligible":True,"events":[{"event_id":10,"original_R":.1,"rebound_R":-.2,"shift":-.3,"actual_flip":True,"control_adjusted_shift":-.01}]},
        {"index":2,"eligible":False}]
    caps,selected = reverse_summary(candidates,10,[0])
    assert not caps["original8_same_focal"] and caps["original8_any_event"]
    assert caps["pool64_any_event"] and caps["pool64_control_qualified"]
    assert selected=={"index":1,"event_id":10}
    assert not flipped(.009,-.1) and flipped(.01,-.01)


def test_oracle_native_validation_and_previous_locked_selection_repeat():
    from sampling_cliff.path_direction import plan_case, outcomes
    frozen,probe = _fixture()
    old = plan_case(frozen,probe)
    actual = outcomes(frozen,old)
    planned = {"probe":old["probe"],"panel":old["panel"],
               "original_indices":[c["index"] for c in old["tested_candidates"]],
               "focal_event_id":old["intervention"]["focal_event_id"] if old["intervention"] else None,
               "predicted_flip":bool(old["intervention"] and old["intervention"]["predicted_flip"])}
    result = oracle_case(frozen,planned,old,actual)
    assert max(result["maximum_errors"].values())<1e-5
    assert len(result["candidates"])==len(old["matching_candidates"])
