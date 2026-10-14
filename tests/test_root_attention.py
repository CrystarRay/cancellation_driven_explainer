import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling_cliff.root_attention import run_with_root_attention
from sampling_cliff.schemas import TargetEvent


class FakeFinder:
    def __init__(self, event_rows=None):
        self.event_rows = event_rows or {}

    def get_temporal_neighbor(self, nodes, cutoffs, num_neighbors, **_kwargs):
        rows = []
        for node in nodes:
            rows.append(
                self.event_rows.get(
                    int(node), [0, int(node) * 10 + 1, int(node) * 10 + 2]
                )
            )
        events = np.asarray(rows, dtype=np.int32)
        neighbors = events + 100
        neighbors[events == 0] = 0
        times = events.astype(np.float32) / 10.0
        return neighbors, events, times


class FakeScaledAttention(torch.nn.Module):
    def forward(self, q, k, v, mask=None):
        scores = k.transpose(1, 2)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e10)
        attention = torch.softmax(scores, dim=2)
        return torch.bmm(attention, v), attention


class FakeMultiHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = FakeScaledAttention()

    def forward(self, q, k, v, mask=None):
        return self.attention(q, k, v, mask=mask)


class FakeAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.multi_head_target = FakeMultiHead()

    def forward(self, src, src_t, seq, seq_t, seq_e, mask):
        values = seq + seq_t + seq_e
        output, attention = self.multi_head_target(
            src.unsqueeze(1), values, values, mask=mask.unsqueeze(1)
        )
        return output.squeeze(1) + src + self.anchor, attention.squeeze(1)


class FakeModel(torch.nn.Module):
    def __init__(self, finder):
        super().__init__()
        self.ngh_finder = finder
        self.attn_model_list = torch.nn.ModuleList([FakeAttention()])

    def _root(self, nodes, cutoffs):
        _, events, times = self.ngh_finder.get_temporal_neighbor(
            nodes, cutoffs, num_neighbors=3
        )
        seq = torch.from_numpy(events.astype(np.float32))[..., None]
        seq_t = torch.from_numpy(times.astype(np.float32))[..., None]
        seq_e = seq * 2
        src = torch.from_numpy(np.asarray(nodes, dtype=np.float32))[..., None]
        src_t = torch.zeros_like(src)
        mask = torch.from_numpy(events == 0)
        return self.attn_model_list[0](src, src_t, seq, seq_t, seq_e, mask)[0]

    def get_prob(self, sources, destinations, cutoffs, logit=True):
        assert logit
        return (self._root(sources, cutoffs) + self._root(destinations, cutoffs)).sum(dim=1)


class FakeFrozen:
    def __init__(self):
        self.device = torch.device("cpu")
        self.num_layers = 1
        self.num_neighbors = 3
        self.neighbor_finder = FakeFinder()
        self.model = FakeModel(self.neighbor_finder)


def test_root_attention_trace_and_self_patch_are_inert():
    frozen = FakeFrozen()
    target = TargetEvent(99, 1, 2, 5.0)
    trace = run_with_root_attention(
        frozen,
        target,
        neighbor_finder=frozen.neighbor_finder,
        side="source",
    )
    patched = run_with_root_attention(
        frozen,
        target,
        neighbor_finder=frozen.neighbor_finder,
        side="source",
        donor=trace.state,
        donor_event_id=12,
        recipient_event_id=12,
        components=frozenset(
            {"neighbor_representation", "edge_feature", "time_encoding", "root_query"}
        ),
    )
    assert trace.logit == patched.logit
    assert trace.top_layer_call_count == 2
    assert patched.patch_count == 1
    assert trace.state.event_ids.tolist() == [[0, 11, 12]]


def test_root_attention_missing_recipient_fails_closed():
    frozen = FakeFrozen()
    target = TargetEvent(99, 1, 2, 5.0)
    trace = run_with_root_attention(
        frozen,
        target,
        neighbor_finder=frozen.neighbor_finder,
        side="source",
    )
    try:
        run_with_root_attention(
            frozen,
            target,
            neighbor_finder=frozen.neighbor_finder,
            side="source",
            donor=trace.state,
            donor_event_id=12,
            recipient_event_id=404,
            components=frozenset({"neighbor_representation"}),
        )
    except ValueError as error:
        assert "recipient event" in str(error)
    else:
        raise AssertionError("Missing recipient event should fail closed")


def test_attention_patch_aligns_events_and_recomputes_output():
    frozen = FakeFrozen()
    target = TargetEvent(99, 1, 2, 5.0)
    donor_finder = FakeFinder({1: [11, 12, 0]})
    recipient_finder = FakeFinder({1: [12, 13, 0]})
    donor = run_with_root_attention(
        frozen, target, neighbor_finder=donor_finder, side="source"
    )
    recipient = run_with_root_attention(
        frozen, target, neighbor_finder=recipient_finder, side="source"
    )
    patched = run_with_root_attention(
        frozen,
        target,
        neighbor_finder=recipient_finder,
        side="source",
        donor=donor.state,
        donor_event_id=11,
        recipient_event_id=13,
        components=frozenset({"attention_weights"}),
    )
    expected_attention = torch.stack(
        [
            donor.state.attention[:, 1],
            donor.state.attention[:, 0],
            torch.zeros_like(donor.state.attention[:, 2]),
        ],
        dim=1,
    )
    assert torch.allclose(patched.state.attention, expected_attention)
    values = recipient.state.seq + recipient.state.seq_t + recipient.state.seq_e
    expected_local = torch.bmm(expected_attention.unsqueeze(1), values).squeeze(1)
    expected_local = expected_local + recipient.state.src
    assert torch.allclose(patched.state.local, expected_local)
    assert not torch.allclose(patched.state.local, recipient.state.local)
