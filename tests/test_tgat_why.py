import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor/qiea"))

from TGNNmodels.xgraph.models.ext.tgat.module import AttnModel
from sampling_cliff.root_attention import run_with_root_attention
from sampling_cliff.schemas import TargetEvent
from sampling_cliff.tgat_why import PATHS, RECONSTRUCTIONS, factorial_terms


class TinyFinder:
    def __init__(self, ids):
        self.ids = ids

    def get_temporal_neighbor(self, nodes, cutoffs, num_neighbors):
        ids = np.array([self.ids if node == 1 else [21, 22, 0] for node in nodes], dtype=np.int32)
        return np.where(ids == 0, 0, ids + 100), ids, ids.astype(np.float32) / 10


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ngh_finder = TinyFinder([11, 12, 0])
        self.attn_model_list = torch.nn.ModuleList([
            AttnModel(2, 2, 2, n_head=2, drop_out=0.0)
        ])

    def root(self, nodes, cutoffs):
        _, ids, times = self.ngh_finder.get_temporal_neighbor(nodes, cutoffs, 3)
        values = torch.from_numpy(ids.astype(np.float32)) / 20
        times = torch.from_numpy(times)
        src = torch.stack([values.sum(1), values[:, 0] + values[:, 1] * 0.3], dim=-1)
        seq = torch.stack([values, values * values], dim=-1)
        seq_t = torch.stack([torch.sin(times), torch.cos(times)], dim=-1)
        seq_e = torch.stack([values * 0.3, values * 0.2 + 0.1], dim=-1)
        mask = torch.from_numpy(ids == 0)
        return self.attn_model_list[0](src, torch.zeros((len(nodes), 1, 2)),
                                       seq, seq_t, seq_e, mask)[0]

    def get_prob(self, source, destination, times, logit=True):
        return (self.root(source, times) * self.root(destination, times)).sum(1)


class TinyFrozen:
    def __init__(self):
        torch.manual_seed(17)
        self.device = torch.device("cpu")
        self.num_layers = 1
        self.num_neighbors = 3
        self.model = TinyModel().eval()
        self.neighbor_finder = self.model.ngh_finder


def _run(frozen, finder, donor=None, components=frozenset(), donor_id=11, recipient_id=13):
    return run_with_root_attention(
        frozen, TargetEvent(99, 1, 2, 8.0), neighbor_finder=finder,
        side="source", donor=donor, donor_event_id=donor_id,
        recipient_event_id=recipient_id, components=components,
    )


def test_split_paths_reconstruct_original_patches_with_and_without_mask():
    frozen = TinyFrozen()
    for outside_ids, inside_ids in (([11, 12, 0], [12, 13, 0]), ([11, 0, 0], [13, 0, 0])):
        donor = _run(frozen, TinyFinder(outside_ids)).state
        recipient = TinyFinder(inside_ids)
        for split, original in RECONSTRUCTIONS.items():
            a = _run(frozen, recipient, donor, PATHS[split])
            b = _run(frozen, recipient, donor, PATHS[original])
            torch.testing.assert_close(a.state.local, b.state.local, rtol=0, atol=1e-7)
            assert abs(a.logit - b.logit) <= 1e-7


def test_query_projection_is_separate_from_bypasses_and_self_patches_are_inert():
    frozen = TinyFrozen()
    finder = TinyFinder([12, 13, 0])
    donor = _run(frozen, TinyFinder([11, 12, 0])).state
    natural = _run(frozen, finder)
    for name in ("projected_query", "attention_residual", "merger_root_state"):
        patched = _run(frozen, finder, donor, PATHS[name])
        assert torch.equal(patched.state.src, natural.state.src)
        if name == "projected_query":
            assert not torch.equal(patched.state.attention, natural.state.attention)
        else:
            assert torch.equal(patched.state.attention, natural.state.attention)
        self_patch = _run(frozen, finder, natural.state, PATHS[name], 13, 13)
        assert self_patch.logit == natural.logit
    all_paths = _run(frozen, finder, natural.state, PATHS["all_five_paths"], 13, 13)
    assert all_paths.logit == natural.logit


def test_raw_factorial_decomposition_detects_additive_and_interacting_cases():
    outside = np.array([1.0, -2.0])
    residual = np.array([0.1, 0.2])
    candidate = np.array([2.0, -1.0])
    root = np.array([-1.0, 3.0])
    e00 = outside + residual
    e01, e10 = e00 + candidate, e00 + root
    e11 = e00 + candidate + root
    terms, error = factorial_terms(outside, e11, e01, e10, e00)
    np.testing.assert_allclose(terms["interaction"], 0, atol=1e-14)
    interaction = np.array([-0.5, 1.5])
    terms, error = factorial_terms(outside, e11 + interaction, e01, e10, e00)
    for name, expected in (("candidate", candidate), ("root_state", root),
                           ("interaction", interaction), ("residual", residual)):
        np.testing.assert_allclose(terms[name], expected, atol=1e-14)
    assert error < 1e-14
