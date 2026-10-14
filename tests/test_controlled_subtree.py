import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling_cliff.candidate_subtree import CandidateSubtreeState
from sampling_cliff.controlled_subtree_experiment import (
    _factorial_interaction,
    _inverse_permutation,
    _permuted_state,
    _valid_count,
)


def _state():
    return CandidateSubtreeState(
        side="source",
        event_id=10,
        root_slot=0,
        node_id=2,
        cutoff=3.0,
        lower_event_ids=np.asarray([[1, 2, 3]], dtype=np.int32),
        src=torch.tensor([0.0]),
        seq=torch.tensor([[1.0], [2.0], [3.0]]),
        seq_t=torch.tensor([[10.0], [20.0], [30.0]]),
        seq_e=torch.tensor([[100.0], [200.0], [300.0]]),
        mask=torch.tensor([False, False, False]),
        local=torch.tensor([0.0]),
        attention=torch.tensor([[0.2, 0.3, 0.5]]),
    )


def test_permutation_helpers_preserve_unselected_fields():
    state = _state()
    permuted = _permuted_state(
        state, [2, 0, 1], fields=frozenset({"edge", "time"})
    )
    assert torch.equal(permuted.seq_e[:, 0], torch.tensor([300.0, 100.0, 200.0]))
    assert torch.equal(permuted.seq_t[:, 0], torch.tensor([30.0, 10.0, 20.0]))
    assert torch.equal(permuted.seq, state.seq)
    assert torch.equal(permuted.mask, state.mask)


def test_edge_permutation_equals_inverse_time_pair_set():
    state = _state()
    permutation = np.asarray([2, 0, 1])
    inverse = _inverse_permutation(permutation)
    edge = _permuted_state(
        state, permutation, fields=frozenset({"edge"})
    )
    time = _permuted_state(
        state, inverse, fields=frozenset({"time"})
    )
    edge_pairs = sorted(zip(edge.seq_e[:, 0].tolist(), edge.seq_t[:, 0].tolist()))
    time_pairs = sorted(zip(time.seq_e[:, 0].tolist(), time.seq_t[:, 0].tolist()))
    assert edge_pairs == time_pairs


def test_valid_count_and_factorial_interaction():
    state = _state()
    assert _valid_count(state) == 3
    assert _factorial_interaction(1.0, 2.0, 3.0, 5.5) == 1.5


def test_invalid_permutation_fails_closed():
    try:
        _permuted_state(_state(), [0, 0, 1], fields=frozenset({"edge"}))
    except ValueError as error:
        assert "every slot" in str(error)
    else:
        raise AssertionError("Invalid permutation should fail closed")
