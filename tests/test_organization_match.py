from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sampling_cliff.model import FrozenTGAT, _load_qiea_classes, build_neighbor_finder
from sampling_cliff.organization_match import (frozen_logit, interaction_metrics, lower_batch,
                                               match_metrics, native_run, orders, tensor_error)
from sampling_cliff.probes import find_root_boundary_probe
from sampling_cliff.schemas import TargetEvent


def _fixture():
    torch.manual_seed(29)
    events = []
    for repeat in range(3):
        for index in range(12):
            events.append((index + 3, 19, float(repeat * 12 + index + 1), len(events) + 1))
    for index in range(12):
        events.append((1, index + 3, float(index + 50), len(events) + 1))
    events.append((1, 2, 100., len(events) + 1))
    events = pd.DataFrame(events, columns=["u", "i", "ts", "idx"])
    cls, model = _load_qiea_classes(Path(__file__).resolve().parents[1] / "vendor/qiea")
    finder = build_neighbor_finder(events, cls)
    frozen = object.__new__(FrozenTGAT)
    frozen.device, frozen.num_layers, frozen.num_neighbors = torch.device("cpu"), 2, 3
    frozen.neighbor_finder = finder
    frozen.model = model(finder, np.zeros((20, 4), dtype=np.float32),
                         np.random.default_rng(29).normal(size=(len(events) + 1, 4)).astype(np.float32),
                         device=frozen.device, num_layers=2, n_head=2, num_neighbors=3,
                         drop_out=0., attn_mode="prod", use_time="time", agg_method="attn").eval()
    for parameter in frozen.model.parameters():
        parameter.requires_grad_(False)
    target = TargetEvent(len(events), 1, 2, 100.)
    probe = find_root_boundary_probe(finder, target, 3, events=events)
    assert probe is not None
    return frozen, probe


def test_magnitude_calipers_do_not_match_direction_automatically():
    original = {key: np.array([1., 0.]) for key in ("value", "key", "weighted_value")}
    changed = {key: np.array([0., 1.]) for key in original}
    result = match_metrics(original, changed)
    assert result["maximum_norm_error"] == 0
    assert result["relative_weighted_vector_change"] > 1


def test_permutations_preserve_padding_and_are_unique():
    result = orders(np.array([False, False, False, True]), 29)
    assert len(result) == 5
    assert all(order[3] == 3 for order in result)
    assert len({tuple(order) for order in result}) == len(result)


def test_native_rebinding_null_and_frozen_reconstruction():
    frozen, probe = _fixture()
    timestamp = probe.crossing_inside_time
    base = native_run(frozen, probe, timestamp)
    assert abs(base["logit"] - frozen_logit(frozen, base)) < 1e-6
    identity = native_run(frozen, probe, timestamp, "rebound", np.arange(3))
    assert identity["logit"] == base["logit"]
    permutation = np.array([2, 0, 1])
    rebound = native_run(frozen, probe, timestamp, "rebound", permutation)
    null = native_run(frozen, probe, timestamp, "joint_null", permutation)
    inverse = native_run(frozen, probe, timestamp, "inverse_content", permutation)
    assert abs(base["logit"] - null["logit"]) < 1e-5
    assert abs(rebound["logit"] - inverse["logit"]) < 1e-5
    assert tensor_error(rebound["local"], base["local"]) > 1e-5
    assert torch.equal(base["packet"]["seq_e"], rebound["applied_packet"]["seq_e"])
    assert torch.equal(base["packet"]["mask"], rebound["applied_packet"]["mask"])
    assert torch.equal(base["packet"]["seq_t"][permutation], rebound["applied_packet"]["seq_t"])
    batch = lower_batch(frozen, base["packet"], [np.arange(3), permutation])
    assert tensor_error(batch[0], base["local"]) < 1e-5
    assert tensor_error(batch[1], rebound["local"]) < 1e-5
    deleted = int(base["root_ids"][0, 2])
    replay = frozen_logit(frozen, base, deleted)
    assert np.isfinite(replay)
    assert frozen.model.ngh_finder is frozen.neighbor_finder
    outside = native_run(frozen, probe, probe.crossing_outside_time)
    outside_patch = native_run(frozen, probe, probe.crossing_outside_time, "rebound", permutation)
    assert outside_patch["logit"] == outside["logit"]


def test_raw_interaction_subtracts_time_controls_and_preserves_signs():
    effects = {org: {condition: {"1": 1., "2": 2.} for condition in
               ("outside_control", "crossing_outside", "crossing_inside", "inside_control")}
               for org in ("original", "rebound", "joint_null")}
    effects["rebound"]["crossing_inside"] = {"1": 1.3, "2": 1.8}
    effects["rebound"]["inside_control"] = {"1": 1.31, "2": 1.79}
    value = interaction_metrics(effects, [1, 2])["interactions"]["rebound"]
    np.testing.assert_allclose(value["vectors"]["crossing"], [.3, -.2])
    assert np.isclose(value["effect"], .24)
    assert np.isclose(value["signed_means"]["crossing"], .05)
