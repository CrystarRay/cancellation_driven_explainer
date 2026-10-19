from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling_cliff.model import _load_qiea_classes
from sampling_cliff.root_attention import RootAttentionState
from sampling_cliff.why_query_paths import (
    ROUTES, VARIANTS, affine_decoder, raw_recomposition, replay_root,
)


def fixture():
    _load_qiea_classes(ROOT / "vendor/qiea")
    from TGNNmodels.xgraph.models.ext.tgat.module import AttnModel
    torch.manual_seed(31)
    module = AttnModel(2, 2, 2, n_head=1, drop_out=0).eval()
    inputs = (torch.randn(1, 2), torch.randn(1, 1, 2), torch.randn(1, 3, 2),
              torch.randn(1, 3, 2), torch.randn(1, 3, 2),
              torch.tensor([[False, False, True]]))
    with torch.no_grad():
        local, attention = module(*inputs)
    state = RootAttentionState(
        "source", np.array([[11, 12, 0]]), np.array([[1, 2, 0]]), np.zeros((1, 3)),
        *inputs, local, attention)
    donor = replace(state, src=state.src + torch.tensor([[2., -3.]]))
    with torch.no_grad():
        local, attention = module(donor.src, donor.src_t, donor.seq, donor.seq_t,
                                  donor.seq_e, donor.mask)
    return module, state, replace(donor, local=local, attention=attention)


def test_query_route_replay_matches_intact_query_transplant_and_self_nulls():
    module, recipient, donor = fixture()
    result = replay_root(module, recipient, donor, 11, 11, frozenset(ROUTES))
    assert torch.allclose(result, donor.local, atol=1e-6, rtol=0)
    for routes in VARIANTS.values():
        result = replay_root(module, recipient, recipient, 11, 11, routes)
        assert torch.allclose(result, recipient.local, atol=1e-6, rtol=0)
    # All temporary hooks must be gone after replay.
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in module.modules())


def test_query_routes_change_only_their_named_computation():
    module, recipient, donor = fixture()
    for selected in ROUTES:
        result = replay_root(module, recipient, donor, 11, 11, frozenset({selected}))
        # Independent reference: change only projection, residual addition, or
        # merger input in an explicit single-head attention calculation.
        q_r = torch.cat((recipient.src.unsqueeze(1), torch.zeros(1, 1, 2), recipient.src_t), 2)
        q_d = torch.cat((donor.src.unsqueeze(1), torch.zeros(1, 1, 2), donor.src_t), 2)
        multi = module.multi_head_target
        tokens = torch.cat((recipient.seq, recipient.seq_e, recipient.seq_t), 2)
        q_projected = multi.w_qs(q_d if selected == "routing" else q_r)
        k, v = multi.w_ks(tokens), multi.w_vs(tokens)
        scores = q_projected @ k.transpose(1, 2) / np.sqrt(6)
        weights = scores.masked_fill(recipient.mask.unsqueeze(1), -1e10).softmax(2)
        residual = q_d if selected == "residual" else q_r
        aggregate = multi.layer_norm(multi.fc(weights @ v) + residual).squeeze(1)
        expected = module.merger(aggregate, donor.src if selected == "merge_skip" else recipient.src)
        assert torch.allclose(result, expected, atol=1e-6, rtol=0)


def test_affine_decoder_uses_one_anchor_across_relu_region_changes():
    class Decoder(torch.nn.Module):
        def forward(self, x, y):
            return torch.relu(x + 2 * y)
    decoder = Decoder()
    anchor = (torch.tensor([[1.]]), torch.tensor([[1.]]))
    affine = affine_decoder(decoder, anchor)
    assert affine(anchor) == 3.
    assert affine((torch.tensor([[-4.]]), anchor[1])) == -2.
    assert float(decoder(torch.tensor([[-4.]]), anchor[1])) == 0.
    natural = raw_recomposition([1., 2.], [3., 1.])
    linear = raw_recomposition([0., 2.], [1., 3.])
    residual = natural - linear
    assert np.array_equal(natural, linear + residual)


def test_packet_and_attention_follow_event_ids_across_slot_reordering():
    module, original, _ = fixture()
    # Outside [11,12,pad] becomes inside [12,13,pad]; 13 replaces 11.
    order = [1, 0, 2]
    recipient = replace(original, event_ids=np.array([[12, 13, 0]]),
                        seq=original.seq[:, order].clone(),
                        seq_t=original.seq_t[:, order].clone(),
                        seq_e=original.seq_e[:, order].clone())
    recipient.seq[:, 1] += 5.
    recipient.seq_t[:, 1] -= 3.
    recipient.seq_e[:, 1] += 2.
    with torch.no_grad():
        local, attention = module(recipient.src, recipient.src_t, recipient.seq,
                                  recipient.seq_t, recipient.seq_e, recipient.mask)
    recipient = replace(recipient, local=local, attention=attention)
    restored = replay_root(module, recipient, original, 11, 13, frozenset({"packet"}))
    assert torch.allclose(restored, original.local, atol=1e-6, rtol=0)
    weighted = replay_root(module, recipient, original, 11, 13, frozenset({"attention_weights"}))
    assert torch.isfinite(weighted).all()
    # The donor's masked slot must remain zero after event alignment.
    from sampling_cliff.why_query_paths import aligned_attention
    aligned = aligned_attention(original, recipient, 11, 13)
    assert torch.equal(aligned[:, 0], original.attention[:, 1])
    assert torch.equal(aligned[:, 1], original.attention[:, 0])
    assert float(aligned[:, 2].sum()) == 0.
