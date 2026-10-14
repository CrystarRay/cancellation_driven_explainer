import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling_cliff.localize_mechanism import event_structural_signatures


def occurrence(event_id, path, slot=0, event_time=1.0):
    return SimpleNamespace(
        root_side="source",
        depth=len(path),
        path=path,
        query_node=1,
        slot=slot,
        neighbor_node=2,
        event_id=event_id,
        event_time=event_time,
    )


def test_signature_ignores_time_but_preserves_path_multiplicity():
    left = [occurrence(3, (1, 3), event_time=1.0), occurrence(3, (2, 3), slot=1)]
    right = [occurrence(3, (1, 3), event_time=9.0), occurrence(3, (2, 3), slot=1)]
    assert event_structural_signatures(left, 3) == event_structural_signatures(right, 3)
    assert event_structural_signatures(left, 3) != event_structural_signatures(right[:1], 3)

