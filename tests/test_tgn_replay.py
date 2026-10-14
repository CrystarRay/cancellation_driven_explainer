import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling_cliff.tgn_replay import iter_replay_batches, memory_backup_max_error
from sampling_cliff.tgn_batch_replay import (
    _batch_boundary,
    _classify,
    _prospective_summary,
)


def test_replay_deletion_preserves_original_batch_boundaries():
    events = pd.DataFrame({"idx": range(1, 8)})
    batches = list(
        iter_replay_batches(
            events,
            stop_event_id=8,
            batch_size=3,
            dropped_event_ids={2},
        )
    )
    assert [batch["idx"].tolist() for batch in batches] == [[1, 3], [4, 5, 6], [7]]


def test_memory_backup_comparison_includes_pending_messages():
    messages = defaultdict(list)
    messages[2].append((torch.tensor([1.0, 2.0]), torch.tensor(3.0)))
    left = (torch.zeros((3, 2)), torch.zeros(3), messages)
    right = (
        left[0].clone(),
        left[1].clone(),
        {2: [(torch.tensor([1.0, 2.0]), torch.tensor(3.0))]},
    )
    assert memory_backup_max_error(left, right) == 0.0
    right[2][2][0] = (torch.tensor([1.0, 2.5]), torch.tensor(3.0))
    assert memory_backup_max_error(left, right) == 0.5


def test_batch_boundary_and_memory_effect_classification():
    assert _batch_boundary(1, 200) == 1
    assert _batch_boundary(200, 200) == 1
    assert _batch_boundary(201, 200) == 201
    assert _classify(0.0, 2.0, 1.0, 1e-6) == "compensation"
    assert _classify(0.0, 1.0, 2.0, 1e-6) == "amplification"
    assert _classify(0.0, 1.0, -0.5, 1e-6) == "direction_reversal"


def test_prospective_summary_uses_absolute_increment():
    cases = [
        {
            "classification": "compensation",
            "contrasts": {"memory_replay_increment": value},
        }
        for value in (-0.2, 0.1, 0.3)
    ]
    summary = _prospective_summary(cases, seed=7)
    assert summary["material_increment_count_at_0_01"] == 3
    assert summary["median_absolute_memory_replay_increment"] == 0.2
