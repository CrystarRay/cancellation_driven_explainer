from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .schemas import DatasetBundle, TargetEvent


REQUIRED_EVENT_COLUMNS = {"u", "i", "ts", "idx"}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    config["_config_path"] = str(config_path)
    return config


def resolve_path(value: str | Path, repository_root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (repository_root / path).resolve()


def load_dataset(config: dict[str, Any], repository_root: Path) -> DatasetBundle:
    paths = config["paths"]
    events_path = resolve_path(paths["events"], repository_root)
    node_features_path = resolve_path(paths["node_features"], repository_root)
    edge_features_path = resolve_path(paths["edge_features"], repository_root)
    for path in (events_path, node_features_path, edge_features_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required asset is missing: {path}")

    events = pd.read_csv(events_path)
    missing = REQUIRED_EVENT_COLUMNS - set(events.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    event_ids = events["idx"].to_numpy(dtype=np.int64)
    expected = np.arange(1, len(events) + 1, dtype=np.int64)
    if not np.array_equal(event_ids, expected):
        raise ValueError("Events must have sequential, one-based idx values")
    if not events["ts"].is_monotonic_increasing:
        raise ValueError("Events must be chronologically sorted")

    node_features = np.load(node_features_path)
    edge_features = np.load(edge_features_path)
    max_node = int(max(events["u"].max(), events["i"].max()))
    if node_features.shape[0] <= max_node:
        raise ValueError("Node features do not cover all node IDs")
    if edge_features.shape[0] <= int(events["idx"].max()):
        raise ValueError("Edge features do not cover all event IDs")
    return DatasetBundle(
        name=str(config["dataset"]),
        events=events,
        node_features=node_features,
        edge_features=edge_features,
    )


def target_from_id(events: pd.DataFrame, event_id: int) -> TargetEvent:
    if event_id < 1 or event_id > len(events):
        raise IndexError(f"Target event ID is outside the dataset: {event_id}")
    row = events.iloc[event_id - 1]
    label = int(row["label"]) if "label" in events.columns else None
    return TargetEvent(
        event_id=int(row["idx"]),
        source=int(row["u"]),
        destination=int(row["i"]),
        timestamp=float(row["ts"]),
        label=label,
    )


def deterministic_test_targets(
    events: pd.DataFrame,
    count: int,
    seed: int,
    test_start_ratio: float,
) -> list[TargetEvent]:
    start = max(1, int(np.floor(len(events) * test_start_ratio)) + 1)
    eligible = np.arange(start, len(events) + 1, dtype=np.int64)
    if count <= 0 or count > len(eligible):
        raise ValueError("Invalid target count")
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(eligible, size=count, replace=False))
    return [target_from_id(events, int(event_id)) for event_id in selected]

