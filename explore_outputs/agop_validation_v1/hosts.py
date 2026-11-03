"""Frozen TGAT and explicitly fixed-checkpoint-memory TGN validation hosts."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "explore_outputs/agop_direct_tgat_v1"
sys.path[:0] = [str(ROOT / "src"), str(PARENT)]
from gates import MessageGates, RecordingFinder
from sampling_cliff.data import load_config, load_dataset, target_from_id
from sampling_cliff.model import FrozenTGAT, sha256_file
from sampling_cliff.tgn_replay import FrozenTGNReplay
from sampling_cliff.trace import trace_receptive_field

ASSETS = Path("/home/chenruizhang/projects/new_direction_for_tgnn")
TGN_SOURCE = Path("/home/chenruizhang/projects/LLM_Counterfactual_for_gnn/T-GNNExplainer")


class Host:
    def __init__(self, dataset, backbone):
        self.dataset, self.backbone = dataset, backbone
        config = load_config(ROOT / ("configs/wikipedia.yaml" if dataset == "wikipedia" else "configs/reddit_batch.yaml"))
        for name in ("events", "node_features", "edge_features", "checkpoint"):
            config["paths"][name] = str(ASSETS / config["paths"][name])
        config["paths"]["qiea_root"] = str(ROOT / "vendor/qiea")
        self.checkpoint = Path(config["paths"]["checkpoint"])
        if backbone == "tgn":
            self.checkpoint = ASSETS / f"explore_outputs/tgnn_sota_comparison/sources/QIEA-TGX-native/TGNNmodels/xgraph/models/checkpoints/tgn_{dataset}_best.pth"
            config["paths"].update(checkpoint=str(self.checkpoint), tgn_source_root=str(TGN_SOURCE))
            config["model"].update(message_dimension=100, memory_dimension=172, memory_update_at_start=False, replay_batch_size=200)
        self.config = config
        self.data = load_dataset(config, ROOT)
        if backbone == "tgat":
            frozen = FrozenTGAT(self.data, config, ROOT)
            self.model, self.neighbor_finder = frozen.model, frozen.neighbor_finder
        else:
            frozen = FrozenTGNReplay(self.data, config, ROOT)
            self.model, self.neighbor_finder = frozen.model, frozen.base_neighbor_finder
            # FrozenTGNReplay resets state for chronological replay. Restore the
            # released memory snapshot for this explicitly conditional estimand.
            self.model.load_state_dict(torch.load(self.checkpoint, map_location="cpu", weights_only=True), strict=True)
            self.model.forbidden_memory_update = True
            self.model.memory_update_at_start = False
            self.memory = self.model.memory.memory.detach().clone()
            self.last_update = self.model.memory.last_update.detach().clone()
            self.max_memory_time = float(self.last_update.max())
            self.pending_message_count = sum(map(len, self.model.memory.messages.values()))
        self.device = torch.device("cpu")
        self.num_layers = 2; self.num_neighbors = 10
        self.checkpoint_sha256 = sha256_file(self.checkpoint)

    def check_state(self):
        if self.model.ngh_finder is not self.neighbor_finder:
            raise RuntimeError("Native finder not restored")
        if self.backbone == "tgn":
            if not torch.equal(self.memory, self.model.memory.memory) or not torch.equal(self.last_update, self.model.memory.last_update):
                raise RuntimeError("TGN memory mutated")
            if sum(map(len, self.model.memory.messages.values())) != self.pending_message_count:
                raise RuntimeError("TGN pending messages mutated")
            if self.model.embedding_module.neighbor_finder is not self.neighbor_finder:
                raise RuntimeError("TGN embedding finder not restored")

    def target(self, event_id):
        target = target_from_id(self.data.events, event_id)
        if self.backbone == "tgn" and self.max_memory_time >= target.timestamp:
            raise RuntimeError("Saved TGN memory is not strictly earlier than query")
        return target

    def trace(self, target):
        return trace_receptive_field(self.neighbor_finder, target, num_layers=2, num_neighbors=10,
                                    recurse_source=self.backbone == "tgat")

    def logit(self, target, preserved_event_ids=None):
        kept = None if preserved_event_ids is None else np.array(sorted(preserved_event_ids), dtype=np.int64)
        with torch.no_grad():
            value = self.model.get_prob(np.array([target.source]), np.array([target.destination]),
                    np.array([target.timestamp]), edge_idx_preserve_list=kept, logit=True)[0]
        return float(value.cpu())

    def attention(self, events):
        records = self.model.atten_weights_list if self.backbone == "tgat" else self.model.embedding_module.atten_weights_list
        scores = np.zeros(len(events)); index = {e:i for i,e in enumerate(events)}
        for record in records:
            ids = record["src_ngh_eidx"].detach().cpu().numpy()
            weights = record["attn_weight"].detach().cpu().numpy()
            if ids.ndim == 2: weights = weights.mean(axis=0)  # TGAT heads.
            for e, w in zip(ids.flat, weights.flat):
                if int(e) in index: scores[index[int(e)]] += float(w)
        return scores

    def gates(self, target, events):
        return (MessageGates if self.backbone == "tgat" else TGNMessageGates)(self, target, events)


class TGNMessageGates(MessageGates):
    def __enter__(self):
        self.original_finder = self.model.ngh_finder
        self.model.set_neighbor_finder(RecordingFinder(self.original_finder, self.stack))
        for module in self.model.embedding_module.attention_models:
            self.handles.append(module.register_forward_pre_hook(self._hook))
        return self

    def __exit__(self, *_):
        for handle in self.handles: handle.remove()
        self.model.set_neighbor_finder(self.original_finder)
        self.stack.clear(); self.current = None
