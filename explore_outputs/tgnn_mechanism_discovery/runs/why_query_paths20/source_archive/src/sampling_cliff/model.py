import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import resolve_path
from .schemas import DatasetBundle, TargetEvent


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_qiea_classes(qiea_root: Path):
    root = str(qiea_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from TGNNmodels.xgraph.models.ext.tgat.graph import NeighborFinder
    from TGNNmodels.xgraph.models.ext.tgat.module import TGAN

    return NeighborFinder, TGAN


def build_neighbor_finder(events, neighbor_finder_class):
    max_node = int(max(events["u"].max(), events["i"].max()))
    adjacency = [[] for _ in range(max_node + 1)]
    for source, destination, timestamp, event_id in events[
        ["u", "i", "ts", "idx"]
    ].itertuples(index=False, name=None):
        item = (int(destination), int(event_id), float(timestamp))
        adjacency[int(source)].append(item)
        reverse = (int(source), int(event_id), float(timestamp))
        adjacency[int(destination)].append(reverse)
    return neighbor_finder_class(adjacency, uniform=False)


class FrozenTGAT:
    def __init__(
        self,
        data: DatasetBundle,
        config: dict[str, Any],
        repository_root: Path,
    ) -> None:
        paths = config["paths"]
        model_config = config["model"]
        self.device = torch.device(config.get("device", "cpu"))
        qiea_root = resolve_path(paths["qiea_root"], repository_root)
        checkpoint = resolve_path(paths["checkpoint"], repository_root)
        neighbor_class, model_class = _load_qiea_classes(qiea_root)
        self.neighbor_finder = build_neighbor_finder(data.events, neighbor_class)
        self.num_layers = int(model_config["num_layers"])
        self.num_neighbors = int(model_config["num_neighbors"])
        self.model = model_class(
            self.neighbor_finder,
            data.node_features,
            data.edge_features,
            device=self.device,
            attn_mode=model_config["attn_mode"],
            use_time=model_config["use_time"],
            agg_method=model_config["agg_method"],
            num_layers=self.num_layers,
            n_head=int(model_config["num_heads"]),
            num_neighbors=self.num_neighbors,
            drop_out=float(model_config["dropout"]),
        )
        state_dict = torch.load(
            checkpoint, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval().to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.checkpoint_path = checkpoint
        self.checkpoint_sha256 = sha256_file(checkpoint)

    def logit(
        self,
        target: TargetEvent,
        *,
        neighbor_finder=None,
        preserved_event_ids: set[int] | None = None,
    ) -> float:
        original_finder = self.model.ngh_finder
        if neighbor_finder is not None:
            self.model.ngh_finder = neighbor_finder
        preserved = None
        if preserved_event_ids is not None:
            preserved = np.asarray(sorted(preserved_event_ids), dtype=np.int64)
        try:
            with torch.no_grad():
                value = self.model.get_prob(
                    np.asarray([target.source], dtype=np.int64),
                    np.asarray([target.destination], dtype=np.int64),
                    np.asarray([target.timestamp], dtype=np.float64),
                    edge_idx_preserve_list=preserved,
                    logit=True,
                )
            return float(value[0].detach().cpu().item())
        finally:
            self.model.ngh_finder = original_finder

