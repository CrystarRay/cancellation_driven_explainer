from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sampling_cliff.history_prediction import contrast_scores, extract_features, fit_ridge, outcome, predict, rho
from sampling_cliff.model import FrozenTGAT, _load_qiea_classes, build_neighbor_finder
from sampling_cliff.probes import find_root_boundary_probe
from sampling_cliff.schemas import TargetEvent


def test_contrast_uses_common_scale_and_preserves_component_cancellation():
    scores = contrast_scores({"history": [3., 4.], "edge": [-3., -4.], "time": [0., 0.]}, [2., 3.])
    assert scores == {"history": 1., "edge": 1., "time": 0., "full": 0.}
    scaled = contrast_scores({"history": [30., 40.], "edge": [-30., -40.], "time": [0., 0.]}, [20., 30.])
    assert scaled == scores


def test_ranks_and_frozen_ridge_do_not_read_holdout_outcomes():
    assert np.isclose(rho([1, 2, 2, 4], [4, 2, 2, 1]), -1)
    assert rho([1, 1, 1], [1, 2, 3]) is None
    rows = [{"features": {"history": float(x)}, "outcome": float(x) / 10} for x in range(1, 10)]
    model = fit_ridge(rows, ["history"])
    holdout = [{"features": {"history": 7.}}, {"features": {"history": 8.}}]
    before = predict(model, holdout)
    for row in holdout:
        row["outcome"] = -1e9
    assert predict(model, holdout) == before
    assert before[1] > before[0]


def test_feature_extraction_uses_outside_finder_and_restores_model():
    torch.manual_seed(13)
    events = []
    for index in range(12):
        events.append((index + 3, 19, float(index + 1), index + 1))
    for index in range(12):
        events.append((1, index + 3, float(index + 20), index + 13))
    events.append((1, 2, 100., 25))
    events = pd.DataFrame(events, columns=["u", "i", "ts", "idx"])
    neighbor_class, model_class = _load_qiea_classes(Path(__file__).resolve().parents[1] / "vendor/qiea")
    finder = build_neighbor_finder(events, neighbor_class)
    frozen = object.__new__(FrozenTGAT)
    frozen.device, frozen.num_layers, frozen.num_neighbors = torch.device("cpu"), 2, 3
    frozen.neighbor_finder = finder
    frozen.model = model_class(finder, np.zeros((20, 2), dtype=np.float32),
                               np.random.default_rng(13).normal(size=(26, 2)).astype(np.float32),
                               device=frozen.device, num_layers=2, n_head=2, num_neighbors=3,
                               drop_out=0., attn_mode="prod", use_time="time", agg_method="attn").eval()
    for parameter in frozen.model.parameters():
        parameter.requires_grad_(False)
    target = TargetEvent(25, 1, 2, 100.)
    probe = find_root_boundary_probe(finder, target, 3, events=events)
    assert probe is not None
    row = extract_features(frozen, events, probe)
    assert frozen.model.ngh_finder is finder
    assert row["native_identity_error"] == 0
    assert row["feature_audit"]["incoming_cutoff"] == probe.crossing_outside_time
    assert row["features"]["history"] > 0
    assert row["feature_audit"]["history_event_ids"]["incoming"]
    assert row == extract_features(frozen, events, probe)
    measured = outcome(frozen, probe)
    assert probe.retimed_event_id not in measured["panel_event_ids"]
    assert probe.displaced_event_id not in measured["panel_event_ids"]
    assert measured["baselines"]["crossing_outside"] == row["outside_logit"]
    assert measured["outcome"]["nl1"]["crossing"] == measured["comparisons"]["crossing"]["normalized_l1"]
