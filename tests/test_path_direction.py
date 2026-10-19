from dataclasses import replace

import numpy as np
import torch

from test_organization_match import _fixture
from sampling_cliff.overlay import RetimedNeighborFinder
from sampling_cliff.path_direction import (NAMES, capture, cross_forecast, forecast,
                                           local_changes, plan_case, top_score)
from sampling_cliff.schemas import TargetEvent
from sampling_cliff.path_direction_analysis import clustered_metric, flip_record


def test_split_key_value_forward_and_derivatives_match_native():
    frozen, probe = _fixture()
    baseline = capture(frozen, probe, probe.crossing_inside_time)
    score, gradients = top_score(frozen, baseline, gradients=True)
    assert abs(score - baseline["logit"]) < 1e-6
    initial = [group["local"].clone() for group in baseline["lower"]]
    eps = .001
    for group_index, gradient in ((0, gradients[0]),
                                  (1, (gradients[1] + gradients[2]).squeeze(0))):
        direction = torch.ones_like(initial[group_index])
        direction /= direction.norm()
        plus, minus = [value.clone() for value in initial], [value.clone() for value in initial]
        plus[group_index] += eps * direction
        minus[group_index] -= eps * direction
        observed = (top_score(frozen, baseline, changed=plus)[0] - top_score(frozen, baseline, changed=minus)[0]) / (2 * eps)
        expected = float((gradient * direction).sum())
        assert np.isclose(observed, expected, atol=3e-4, rtol=.02), (observed, expected)


def test_coherent_rebinding_survives_ancestor_deletion_and_joint_null():
    frozen, probe = _fixture()
    original = capture(frozen, probe, probe.crossing_inside_time)
    side = 0 if probe.root_side == "source" else 1
    row, = np.flatnonzero(original["root_ids"][side] == probe.retimed_event_id)
    group = side * 2 + 1
    event = int(original["lower"][group]["ids"][row, 0])
    permutation = [2, 0, 1]
    rebound = capture(frozen, probe, probe.crossing_inside_time, "rebound", permutation, reference=original)
    removed = capture(frozen, probe, probe.crossing_inside_time, "rebound", permutation,
                      deleted=event, reference=original)
    before = {int(edge): rebound["lower"][group]["packet"]["seq_t"][row, slot]
              for slot, edge in enumerate(rebound["lower"][group]["ids"][row]) if edge}
    removed_row, = np.flatnonzero(removed["root_ids"][side] == probe.retimed_event_id)
    for slot, edge in enumerate(removed["lower"][group]["ids"][removed_row]):
        if edge:
            assert torch.equal(before[int(edge)], removed["lower"][group]["packet"]["seq_t"][removed_row, slot])
    deltas = local_changes(frozen, rebound, [event])[event]
    changed = [group["local"] - delta for group, delta in zip(rebound["lower"], deltas)]
    assert abs(top_score(frozen, rebound, event, changed=changed)[0] - removed["logit"]) < 1e-5
    joint = capture(frozen, probe, probe.crossing_inside_time, "joint_null", permutation,
                    deleted=event, reference=original)
    normal = capture(frozen, probe, probe.crossing_inside_time, deleted=event)
    assert abs(joint["logit"] - normal["logit"]) < 1e-5


def test_local_empty_window_uses_native_padding_values():
    frozen, _probe = _fixture()
    model = frozen.model
    saved = []
    handle = model.attn_model_list[0].register_forward_pre_hook(
        lambda _module, args: saved.append({name: value.detach().clone() for name, value in zip(NAMES, args)}))
    with torch.no_grad():
        before = model.tem_conv(np.asarray([3]), np.asarray([2.]), 1)
    handle.remove()
    ids = frozen.neighbor_finder.get_temporal_neighbor([3], [2.], 3)[1]
    baseline = {"lower": [{"local": before, "packet": saved[0], "ids": ids, "cutoffs": [2.]}]}
    delta = local_changes(frozen, baseline, [1])[1][0]
    previous = model.ngh_finder
    try:
        model.ngh_finder = RetimedNeighborFinder(previous, masked_event_ids={1})
        with torch.no_grad():
            expected = model.tem_conv(np.asarray([3]), np.asarray([2.]), 1)
    finally:
        model.ngh_finder = previous
    torch.testing.assert_close(before - delta, expected, atol=1e-5, rtol=0)


def test_forecast_is_not_exact_recomposition_and_route_clamps_are_finite():
    frozen, probe = _fixture()
    probe = replace(probe, target=TargetEvent(probe.target.event_id, 1, 19, probe.target.timestamp))
    planned = plan_case(frozen, probe)
    assert planned["panel"]
    for row in planned["cross"].values():
        assert np.isclose(row["history"], sum(row["terms"].values()))
        assert 0 <= row["coherence"] <= 1 + 1e-12
    baseline = capture(frozen, probe, probe.crossing_inside_time)
    event = planned["panel"][0]
    prediction, deltas = forecast(frozen, baseline, [event])
    assert "all" in prediction["events"][str(event)]
    for mode in ("value", "root"):
        restored = capture(frozen, probe, probe.crossing_inside_time, deleted=event,
                           reference=baseline, restore=mode)
        assert np.isfinite(restored["logit"])
        natural = capture(frozen, probe, probe.crossing_inside_time, deleted=event)
        for side in (0, 1):
            assert torch.equal(restored["top"][side]["seq"], natural["top"][side]["seq"])
            if mode == "root":
                assert torch.equal(restored["top"][side]["src"], baseline["top"][side]["src"])
            else:
                assert torch.equal(restored["top"][side]["src"], natural["top"][side]["src"])
    assert frozen.model.ngh_finder is frozen.neighbor_finder


def test_feature_planning_never_evaluates_full_masked_queries():
    from unittest.mock import patch
    from sampling_cliff import path_direction
    frozen, probe = _fixture()
    original = path_direction.capture
    def guarded(*args, **kwargs):
        assert kwargs.get("deleted") is None
        return original(*args, **kwargs)
    with patch.object(path_direction, "capture", guarded):
        planned = path_direction.plan_case(frozen, probe)
    assert planned["cross"]


def test_cluster_bootstrap_and_failed_neutral_flips_are_not_event_independent():
    cases = [[{"y": .1, "p": .1}] * 20, [{"y": -.1, "p": .1}]]
    metric = clustered_metric(cases, "y", "p")
    assert np.isclose(metric["direction_accuracy"], 20/21)
    assert metric["cluster_bootstrap_95_interval"] == [0., 1.]
    flips = flip_record([{"predicted_flip": True, "corresponding_flip": True},
                         {"predicted_flip": True, "corresponding_flip": False}])
    assert flips["count"] == 2 and flips["success_rate"] == .5
