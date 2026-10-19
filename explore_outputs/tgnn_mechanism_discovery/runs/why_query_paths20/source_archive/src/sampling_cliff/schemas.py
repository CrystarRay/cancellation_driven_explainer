from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TargetEvent:
    event_id: int
    source: int
    destination: int
    timestamp: float
    label: int | None = None


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    events: Any
    node_features: Any
    edge_features: Any


@dataclass(frozen=True)
class SampleOccurrence:
    root_side: str
    depth: int
    path: tuple[int, ...]
    query_node: int
    cutoff: float
    slot: int
    neighbor_node: int
    event_id: int
    event_time: float

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["path"] = list(self.path)
        return row


@dataclass(frozen=True)
class BoundaryProbe:
    target: TargetEvent
    context_node: int
    context_cutoff: float
    root_side: str
    retimed_event_id: int
    displaced_event_id: int
    boundary_time: float
    crossing_outside_time: float
    crossing_inside_time: float
    outside_control_time: float
    inside_control_time: float

    @property
    def crossing_delta(self) -> float:
        return self.crossing_inside_time - self.crossing_outside_time

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["target"] = asdict(self.target)
        return row

