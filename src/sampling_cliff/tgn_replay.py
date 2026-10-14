from __future__ import annotations

import json
import math
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch

from .data import load_config, load_dataset, resolve_path, target_from_id
from .model import build_neighbor_finder, sha256_file


def _load_tgn_classes(tgn_source_root: Path, qiea_root: Path):
    for path in (tgn_source_root.resolve(), qiea_root.resolve()):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)

    from TGNNmodels.xgraph.models.ext.tgat.graph import NeighborFinder
    from tgnnexplainer.xgraph.models.ext.tgn.model.tgn import TGN
    from tgnnexplainer.xgraph.models.ext.tgn.utils.data_processing import (
        compute_time_statistics,
    )

    return NeighborFinder, TGN, compute_time_statistics


def iter_replay_batches(
    events: pd.DataFrame,
    *,
    stop_event_id: int,
    batch_size: int,
    dropped_event_ids: set[int] | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield original, anchored batches strictly before ``stop_event_id``.

    Dropping an event does not shift later events into a different batch. This
    matters because TGN memory updates are batch-stateful.
    """

    if stop_event_id < 1 or stop_event_id > len(events) + 1:
        raise ValueError("stop_event_id is outside the event stream")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    dropped = dropped_event_ids or set()
    for start in range(0, stop_event_id - 1, batch_size):
        end = min(start + batch_size, stop_event_id - 1)
        batch = events.iloc[start:end]
        if dropped:
            batch = batch.loc[~batch["idx"].isin(dropped)]
        if not batch.empty:
            yield batch


def memory_backup_max_error(left, right) -> float:
    """Maximum absolute error across memory, timestamps, and pending messages."""

    errors = [
        float(torch.max(torch.abs(left[0] - right[0])).item()),
        float(torch.max(torch.abs(left[1] - right[1])).item()),
    ]
    if set(left[2]) != set(right[2]):
        return math.inf
    for node_id in left[2]:
        left_messages = left[2][node_id]
        right_messages = right[2][node_id]
        if len(left_messages) != len(right_messages):
            return math.inf
        for (left_value, left_time), (right_value, right_time) in zip(
            left_messages, right_messages
        ):
            errors.append(float(torch.max(torch.abs(left_value - right_value)).item()))
            errors.append(float(torch.max(torch.abs(left_time - right_time)).item()))
    return max(errors, default=0.0)


class FrozenTGNReplay:
    """Frozen TGN weights with explicit, deterministic chronological memory replay."""

    def __init__(
        self,
        data,
        config: dict[str, Any],
        repository_root: Path,
    ) -> None:
        paths = config["paths"]
        model_config = config["model"]
        self.data = data
        self.device = torch.device(config.get("device", "cpu"))
        self.batch_size = int(model_config["replay_batch_size"])
        self.num_neighbors = int(model_config["num_neighbors"])
        self.checkpoint_path = resolve_path(paths["checkpoint"], repository_root)
        tgn_source_root = resolve_path(paths["tgn_source_root"], repository_root)
        qiea_root = resolve_path(paths["qiea_root"], repository_root)
        neighbor_class, model_class, compute_time_statistics = _load_tgn_classes(
            tgn_source_root, qiea_root
        )
        self._neighbor_class = neighbor_class
        self.base_neighbor_finder = build_neighbor_finder(
            data.events, self._neighbor_class
        )
        time_statistics = compute_time_statistics(
            data.events["u"].to_numpy(),
            data.events["i"].to_numpy(),
            data.events["ts"].to_numpy(),
        )
        self.model = model_class(
            self.base_neighbor_finder,
            data.node_features,
            data.edge_features,
            device=self.device,
            n_layers=int(model_config["num_layers"]),
            n_heads=int(model_config["num_heads"]),
            dropout=float(model_config["dropout"]),
            use_memory=True,
            forbidden_memory_update=False,
            memory_update_at_start=bool(model_config["memory_update_at_start"]),
            message_dimension=int(model_config["message_dimension"]),
            memory_dimension=int(model_config["memory_dimension"]),
            embedding_module_type="graph_attention",
            message_function="identity",
            mean_time_shift_src=time_statistics[0],
            std_time_shift_src=time_statistics[1],
            mean_time_shift_dst=time_statistics[2],
            std_time_shift_dst=time_statistics[3],
            n_neighbors=self.num_neighbors,
            aggregator_type="last",
            memory_updater_type="gru",
            use_destination_embedding_in_message=False,
            use_source_embedding_in_message=False,
            dyrep=False,
        )
        state_dict = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval().to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.checkpoint_sha256 = sha256_file(self.checkpoint_path)
        # The experiment reconstructs memory under frozen final weights. It
        # intentionally does not use the checkpoint's saved evaluation memory.
        self.reset_memory()

    def reset_memory(self) -> None:
        self.model.memory.__init_memory__()

    def filtered_neighbor_finder(self, dropped_event_ids: set[int]):
        events = self.data.events.loc[
            ~self.data.events["idx"].isin(dropped_event_ids)
        ]
        return build_neighbor_finder(events, self._neighbor_class)

    def set_neighbor_finder(self, neighbor_finder) -> None:
        self.model.set_neighbor_finder(neighbor_finder)

    def replay_until(
        self,
        stop_event_id: int,
        *,
        neighbor_finder,
        dropped_event_ids: set[int] | None = None,
    ) -> None:
        self.reset_memory()
        self.set_neighbor_finder(neighbor_finder)
        self.model.forbidden_memory_update = False
        with torch.no_grad():
            for batch in iter_replay_batches(
                self.data.events,
                stop_event_id=stop_event_id,
                batch_size=self.batch_size,
                dropped_event_ids=dropped_event_ids,
            ):
                size = len(batch)
                self.model.compute_temporal_embeddings(
                    batch["u"].to_numpy(dtype=np.int64),
                    batch["i"].to_numpy(dtype=np.int64),
                    np.zeros(size, dtype=np.int64),
                    batch["ts"].to_numpy(dtype=np.float64),
                    batch["idx"].to_numpy(dtype=np.int64),
                    n_neighbors=self.num_neighbors,
                )
                self.model.memory.detach_memory()

    def replay_range(
        self,
        start_event_id: int,
        stop_event_id: int,
        *,
        neighbor_finder,
        dropped_event_ids: set[int] | None = None,
    ) -> None:
        """Continue replay from an original batch boundary to a stop event."""

        if (start_event_id - 1) % self.batch_size != 0:
            raise ValueError("start_event_id must be an original batch boundary")
        if stop_event_id < start_event_id:
            raise ValueError("stop_event_id precedes start_event_id")
        self.set_neighbor_finder(neighbor_finder)
        self.model.forbidden_memory_update = False
        dropped = dropped_event_ids or set()
        with torch.no_grad():
            start_index = start_event_id - 1
            stop_index = stop_event_id - 1
            for batch_start in range(start_index, stop_index, self.batch_size):
                batch_end = min(batch_start + self.batch_size, stop_index)
                batch = self.data.events.iloc[batch_start:batch_end]
                if dropped:
                    batch = batch.loc[~batch["idx"].isin(dropped)]
                if batch.empty:
                    continue
                size = len(batch)
                self.model.compute_temporal_embeddings(
                    batch["u"].to_numpy(dtype=np.int64),
                    batch["i"].to_numpy(dtype=np.int64),
                    np.zeros(size, dtype=np.int64),
                    batch["ts"].to_numpy(dtype=np.float64),
                    batch["idx"].to_numpy(dtype=np.int64),
                    n_neighbors=self.num_neighbors,
                )
                self.model.memory.detach_memory()

    def backup_memory(self):
        return self.model.memory.backup_memory()

    def restore_memory(self, backup) -> None:
        self.model.memory.restore_memory(backup)

    def materialized_memory(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return memory after applying pending messages without mutating state."""

        nodes = list(range(self.model.n_nodes))
        with torch.no_grad():
            memory, last_update = self.model.get_updated_memory(
                nodes, self.model.memory.messages
            )
        return memory.detach().clone(), last_update.detach().clone()

    def logit(self, target, *, neighbor_finder) -> float:
        self.set_neighbor_finder(neighbor_finder)
        previous = self.model.forbidden_memory_update
        self.model.forbidden_memory_update = True
        try:
            with torch.no_grad():
                value = self.model.get_prob(
                    np.asarray([target.source], dtype=np.int64),
                    np.asarray([target.destination], dtype=np.int64),
                    np.asarray([target.timestamp], dtype=np.float64),
                    logit=True,
                )
            return float(value[0].detach().cpu().item())
        finally:
            self.model.forbidden_memory_update = previous


def _state_difference(left, right) -> dict[str, float | int]:
    memory_delta = right[0] - left[0]
    last_update_delta = right[1] - left[1]
    row_norms = torch.linalg.vector_norm(memory_delta, dim=1)
    return {
        "memory_l2": float(torch.linalg.vector_norm(memory_delta).item()),
        "memory_max_abs": float(torch.max(torch.abs(memory_delta)).item()),
        "memory_changed_node_count": int(torch.count_nonzero(row_norms > 1e-8).item()),
        "last_update_max_abs": float(torch.max(torch.abs(last_update_delta)).item()),
        "last_update_changed_node_count": int(
            torch.count_nonzero(torch.abs(last_update_delta) > 1e-8).item()
        ),
    }


def run_tgn_replay_smoke(
    config_path: str | Path, output_path: str | Path | None = None
) -> dict[str, Any]:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    data = load_dataset(config, repository_root)
    replay = FrozenTGNReplay(data, config, repository_root)
    target_event_id = int(config["pilot"]["target_event_id"])
    dropped_event_id = int(config["pilot"]["dropped_event_id"])
    if dropped_event_id >= target_event_id:
        raise ValueError("The dropped event must precede the target event")
    target = target_from_id(data.events, target_event_id)
    dropped = {dropped_event_id}
    filtered_finder = replay.filtered_neighbor_finder(dropped)

    # Original chronological world.
    replay.replay_until(target_event_id, neighbor_finder=replay.base_neighbor_finder)
    original_logit = replay.logit(target, neighbor_finder=replay.base_neighbor_finder)
    original_backup = replay.backup_memory()
    original_materialized = replay.materialized_memory()
    before_prediction = replay.backup_memory()
    _ = replay.logit(target, neighbor_finder=replay.base_neighbor_finder)
    prediction_mutation_error = memory_backup_max_error(
        before_prediction, replay.backup_memory()
    )

    # Independent no-op replay identity.
    replay.replay_until(target_event_id, neighbor_finder=replay.base_neighbor_finder)
    repeated_logit = replay.logit(target, neighbor_finder=replay.base_neighbor_finder)
    repeated_backup = replay.backup_memory()

    # Snapshot restore identity.
    replay.reset_memory()
    replay.restore_memory(original_backup)
    restored_logit = replay.logit(target, neighbor_finder=replay.base_neighbor_finder)

    # Frozen-memory deletion: remove the edge from message passing only.
    replay.restore_memory(original_backup)
    frozen_logit = replay.logit(target, neighbor_finder=filtered_finder)
    frozen_materialized = replay.materialized_memory()

    # Chronological deletion: remove the edge from both message passing and
    # every later memory update, preserving original batch boundaries.
    replay.replay_until(
        target_event_id,
        neighbor_finder=filtered_finder,
        dropped_event_ids=dropped,
    )
    chronological_logit = replay.logit(target, neighbor_finder=filtered_finder)
    chronological_materialized = replay.materialized_memory()

    tolerance = float(config["pilot"]["identity_tolerance"])
    identity_gates = {
        "repeat_logit_absolute_error": abs(repeated_logit - original_logit),
        "repeat_memory_max_error": memory_backup_max_error(
            original_backup, repeated_backup
        ),
        "restore_logit_absolute_error": abs(restored_logit - original_logit),
        "prediction_memory_mutation_max_error": prediction_mutation_error,
        "frozen_materialized_memory_max_error": float(
            torch.max(torch.abs(frozen_materialized[0] - original_materialized[0])).item()
        ),
    }
    failed = {key: value for key, value in identity_gates.items() if value > tolerance}
    if failed:
        raise RuntimeError(f"TGN replay identity gate failed: {failed}")

    paths = config["paths"]
    result = {
        "status": "pipeline_smoke_not_scientific_evidence",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path).resolve()),
        "seed": seed,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": str(replay.device),
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "assets": {
            "events_sha256": sha256_file(resolve_path(paths["events"], repository_root)),
            "node_features_sha256": sha256_file(
                resolve_path(paths["node_features"], repository_root)
            ),
            "edge_features_sha256": sha256_file(
                resolve_path(paths["edge_features"], repository_root)
            ),
            "checkpoint_sha256": replay.checkpoint_sha256,
        },
        "estimand": {
            "weights": "frozen final checkpoint parameters",
            "memory_initialization": "all-zero",
            "replay_batch_size": replay.batch_size,
            "batch_boundaries": "anchored to original event IDs",
            "target_event_id": target_event_id,
            "dropped_event_id": dropped_event_id,
        },
        "identity_tolerance": tolerance,
        "identity_gates": identity_gates,
        "conditions": {
            "original_replay_logit": original_logit,
            "frozen_memory_deleted_neighborhood_logit": frozen_logit,
            "chronological_replay_deleted_logit": chronological_logit,
        },
        "contrasts": {
            "frozen_neighborhood_effect": frozen_logit - original_logit,
            "total_chronological_deletion_effect": chronological_logit
            - original_logit,
            "memory_replay_increment": chronological_logit - frozen_logit,
        },
        "chronological_vs_original_materialized_state": _state_difference(
            original_materialized, chronological_materialized
        ),
    }
    destination = Path(output_path) if output_path else (
        repository_root
        / "explore_outputs/tgnn_mechanism_discovery/results/tgn_replay_smoke.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    return result
