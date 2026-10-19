"""Native two-layer TGAT local-response / nonlinear-readout explainer.

All events in the native computational graph are candidates. Native singleton
responses calibrate an additive first-layer surrogate. Greedy joint readout
search returns one coalition per cardinality for the host fidelity evaluator.
"""
import copy
import time

import numpy as np
import torch

from Config.config import CONFIG
from DyGLib.models.TGAT import TGAT
from DyGLib.utils.utils import BatchSubgraphs


class InteractionExplainer:
    def __init__(self, model, sampler):
        self.model = model
        self.backbone = model.backbone
        self.sampler = sampler
        self.config = CONFIG()
        if not isinstance(self.backbone, TGAT) or self.backbone.num_layers != 2:
            raise ValueError("This mechanism port requires the host's two-layer TGAT")
        self.chunk_size = 16
        self.last_audit = None

    def initialize(self):
        if self.model.training:
            raise ValueError("Explaining requires a frozen model in eval mode")

    def _graphs(self, src, dst, timestamp):
        graphs = []
        for node in (src, dst):
            arrays = self.sampler.get_multi_hop_neighbors(
                2, np.array([node]), np.array([timestamp]), self.config.model.num_neighbors)
            graph = BatchSubgraphs(*arrays, self.sampler.get_edge_features_for_multi_hop(arrays[1]))
            graph.to(self.config.model.device)
            graphs.append(graph)
        return graphs

    @torch.no_grad()
    def _native(self, sets, capture=False):
        """Batched exact deletions with the same keep_events as native evaluation."""
        batch = len(sets)
        kept = np.tile(np.append(self.events, 0), (batch, 1))
        for row, deleted in enumerate(sets):
            kept[row, np.isin(kept[row], deleted)] = 0
        graphs = [copy.deepcopy(g) for g in self.graphs]
        for graph in graphs:
            graph.repeat_nodes(batch)
            graph.keep_events(kept)
        layers = []
        hook = None
        if capture:
            hook = self.backbone.projectors[0].register_forward_hook(
                lambda module, args, output: layers.append(output.detach().clone()))
        try:
            logits = self.model(
                np.full(batch, self.src), np.full(batch, self.dst), np.full(batch, self.timestamp),
                src_subgraphs=graphs[0], dst_subgraphs=graphs[1],
                time_gap=self.config.model.time_gap, edges_are_positive=False,
                num_neighbors=self.config.model.num_neighbors).reshape(-1)
        finally:
            if hook is not None:
                hook.remove()
        self.native_instances += batch
        if not capture:
            return logits
        if len(layers) != 4:
            raise RuntimeError(f"Unexpected native first-layer call structure: {len(layers)}")
        return logits, [x.reshape(batch, -1, x.shape[-1]) for x in layers]

    @torch.no_grad()
    def _surrogate(self, deletion_masks):
        """Native top attention/projector/head on summed lower-layer responses."""
        mask = torch.as_tensor(deletion_masks, device=self.device, dtype=self.dtype)
        batch = len(mask)
        states = [base.expand(batch, -1, -1) + torch.einsum("bn,nkd->bkd", mask, delta)
                  for base, delta in zip(self.base, self.deltas)]
        outputs = []
        for side, node in enumerate((self.src, self.dst)):
            graph = self.graphs[side]
            root_events = graph.events[0][0]
            removed = np.zeros((batch, len(root_events)), dtype=bool)
            valid_slots = root_events != 0
            indices = np.searchsorted(self.events, root_events[valid_slots])
            removed[:, valid_slots] = deletion_masks[:, indices]
            nodes = np.repeat(graph.nodes[0], batch, axis=0)
            timestamps = np.repeat(graph.timestamps[0], batch, axis=0)
            nodes[removed] = 0
            timestamps[removed] = 0
            removed_tensor = torch.as_tensor(removed, device=self.device)
            features = graph.event_features[0].expand(batch, -1, -1).clone()
            features[removed_tensor] = 0
            attention = graph.event_attention[0].expand(batch, -1).clone()
            attention[removed_tensor] = 0
            node_attention = graph.node_attention[0].expand(batch, -1).clone()
            node_attention[removed_tensor] = 0
            neighbors = states[2 * side + 1] * node_attention.unsqueeze(-1)
            query = states[2 * side][:, 0]
            node_time = self.backbone.time_encoder(torch.zeros(batch, 1, device=self.device))
            neighbor_time = self.backbone.time_encoder(
                torch.as_tensor(self.timestamp - timestamps, device=self.device, dtype=torch.float32))
            top, _ = self.backbone.temporal_conv_layers[1](
                node_features=query, node_time_features=node_time,
                neighbor_node_features=neighbors, neighbor_node_time_features=neighbor_time,
                neighbor_node_edge_features=features, neighbor_masks=nodes, edge_attn=attention)
            raw = self.backbone.node_features[node].unsqueeze(0).expand(batch, -1)
            outputs.append(self.backbone.projectors[1](torch.cat((top, raw), dim=-1)))
        self.surrogate_instances += batch
        return self.model.model(*outputs).reshape(-1)

    def _predict(self, masks):
        predictions = []
        for start in range(0, len(masks), self.chunk_size):
            part = masks[start:start + self.chunk_size]
            values = self._surrogate(part)
            weights = torch.as_tensor(part, device=self.device, dtype=self.dtype)
            values = values + self.calibration_base + weights @ self.calibration_singletons
            predictions.append(values.detach().cpu().numpy())
        return np.concatenate(predictions)

    @torch.no_grad()
    def explain_instance(self, src, dst, timestamp, silent=True):
        started = time.monotonic()
        self.src, self.dst, self.timestamp = int(src), int(dst), float(timestamp)
        self.graphs = self._graphs(src, dst, timestamp)
        self.events = np.unique(np.concatenate([g.get_events().reshape(-1) for g in self.graphs]))
        self.events = self.events[self.events != 0]
        if not len(self.events):
            raise ValueError("No events in the native computational subgraph")
        self.native_instances = self.surrogate_instances = 0
        baseline, self.base = self._native([()], capture=True)
        self.device, self.dtype = baseline.device, baseline.dtype
        self.f0 = float(baseline[0])
        singles, layer_batches = [], [[], [], [], []]
        for start in range(0, len(self.events), self.chunk_size):
            values, layers = self._native([(e,) for e in self.events[start:start + self.chunk_size]], capture=True)
            singles.append(values)
            for i, layer in enumerate(layers):
                layer_batches[i].append(layer)
        single_logits = torch.cat(singles)
        self.deltas = [torch.cat(parts) - base for parts, base in zip(layer_batches, self.base)]
        identity = np.eye(len(self.events), dtype=bool)
        g0 = self._surrogate(np.zeros((1, len(self.events)), dtype=bool))[0]
        gs = torch.cat([self._surrogate(identity[s:s + self.chunk_size])
                        for s in range(0, len(self.events), self.chunk_size)])
        errors = torch.abs(gs - single_logits)
        baseline_error = abs(float(g0) - self.f0)
        maximum_error = float(errors.max())
        if max(baseline_error, maximum_error) > 1e-5:
            raise RuntimeError(f"Native identity failed: base={baseline_error}, singles={maximum_error}")
        self.calibration_base = baseline[0] - g0
        self.calibration_singletons = (single_logits - baseline[0]) - (gs - g0)
        selected = np.zeros(len(self.events), dtype=bool)
        coalitions = np.zeros((len(self.events), len(self.events)), dtype=np.int64)
        chosen_predictions = []
        for size in range(len(self.events)):
            remaining = np.flatnonzero(~selected)
            proposals = np.repeat(selected[None, :], len(remaining), axis=0)
            proposals[np.arange(len(remaining)), remaining] = True
            scores = self._predict(proposals)
            best = int(np.argmax(np.abs(scores - self.f0)))
            selected[remaining[best]] = True
            coalitions[size, :size + 1] = self.events[selected]
            chosen_predictions.append(float(scores[best]))
        self.last_audit = {
            "candidate_count": len(self.events), "candidate_events": self.events.tolist(),
            "original_logit": self.f0, "baseline_identity_error": baseline_error,
            "singleton_identity_max_error": maximum_error,
            "singleton_logits": single_logits.cpu().tolist(),
            "singleton_signed_effects": (baseline[0] - single_logits).cpu().tolist(),
            "selected_surrogate_logits_by_size": chosen_predictions,
            "native_model_instances_for_selection": self.native_instances,
            "surrogate_model_instances": self.surrogate_instances,
            "seconds": time.monotonic() - started,
            "variant": "native_v1_all_events_greedy_abs_deletion"}
        return coalitions

    def build_coalitions(self, explanation):
        # Author evaluator reconstructs these same recent-neighbor subgraphs.
        return explanation, None, None


def make_explainer(model, full_sampler, train_sampler, full_data,
                   train_data, full_random_sampler, edge_features):
    return InteractionExplainer(model, full_sampler)
