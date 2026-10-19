"""Joint first-layer response explainer under QIEA's native deletion semantics.

Each fixed (node,time) context is aligned by identity, so native compaction of
retained root neighbors cannot mix responses from different events. Only native
singletons are queried during selection. Joint sets use the original top layer.
"""
import numpy as np
import torch

from common import inputs


class JointResponse:
    def __init__(self, model, case):
        if model.num_layers != 2 or any(type(layer).__name__ != "AttnModel" for layer in model.attn_model_list):
            raise ValueError("The surrogate requires two-layer attention TGAT")
        self.model, self.case = model, case
        self.events = np.asarray(case["candidates"], dtype=np.int64)
        self.root_nodes = np.asarray(case["target"][:2], dtype=np.int64)
        self.timestamp = float(case["target"][2])
        self.root_times = np.full(2, self.timestamp)
        self.device = model.device
        self.contexts = [(int(n), float(t)) for n, t in zip(self.root_nodes, self.root_times)]
        nodes, _, times = self.neighbors(())
        for pair in zip(nodes.ravel(), times.ravel()):
            key = (int(pair[0]), float(pair[1]))
            if key not in self.contexts:
                self.contexts.append(key)
        if (0, 0.0) not in self.contexts:
            self.contexts.append((0, 0.0))
        self.context_index = {key: i for i, key in enumerate(self.contexts)}
        self.context_nodes = np.array([x[0] for x in self.contexts], dtype=np.int64)
        self.context_times = np.array([x[1] for x in self.contexts], dtype=np.float64)
        self.native_full_calls = self.partial_calls = self.surrogate_calls = 0

    def kept(self, deleted):
        return self.events[~np.isin(self.events, deleted)]

    def neighbors(self, deleted):
        return self.model.ngh_finder.get_temporal_neighbor(
            self.root_nodes, self.root_times, num_neighbors=self.model.num_neighbors,
            edge_idx_preserve_list=self.kept(deleted))

    def lower(self, deleted):
        self.partial_calls += 1
        self.model.atten_weights_list = []
        return self.model.tem_conv(self.context_nodes, self.context_times, 1,
                                   edge_idx_preserve_list=self.kept(deleted)).detach()

    def native(self, deleted):
        self.native_full_calls += 1
        return float(self.model.get_prob(*inputs(self.case["target"]),
                                        edge_idx_preserve_list=self.kept(deleted), logit=True)[0])

    def approximate(self, masks):
        masks = np.asarray(masks, dtype=bool)
        count = len(masks)
        weights = torch.as_tensor(masks, dtype=self.base.dtype, device=self.device)
        states = self.base[None] + torch.einsum("bn,ncd->bcd", weights, self.deltas)
        node_rows, edge_rows, time_rows, index_rows = [], [], [], []
        for mask in masks:
            nodes, edges, times = self.neighbors(self.events[mask])
            node_rows.append(nodes)
            edge_rows.append(edges)
            time_rows.append(times)
            index_rows.append([[self.context_index[(int(n), float(t))] for n, t in zip(ns, ts)]
                               for ns, ts in zip(nodes, times)])
        node_rows = np.asarray(node_rows)
        edge_rows = torch.as_tensor(np.asarray(edge_rows), dtype=torch.long, device=self.device)
        time_rows = np.asarray(time_rows)
        index_rows = torch.as_tensor(np.asarray(index_rows), dtype=torch.long, device=self.device)
        outputs = []
        for side in (0, 1):
            root_index = self.context_index[(int(self.root_nodes[side]), self.timestamp)]
            src = states[:, root_index]
            seq = states[torch.arange(count, device=self.device)[:, None], index_rows[:, side]]
            src_time = self.model.time_encoder(torch.zeros(count, 1, device=self.device))
            delta = torch.as_tensor(self.timestamp-time_rows[:, side], dtype=torch.float32, device=self.device)
            seq_time = self.model.time_encoder(delta)
            seq_edge = self.model.edge_raw_embed[edge_rows[:, side]]
            missing = torch.as_tensor(node_rows[:, side] == 0, device=self.device)
            value, _ = self.model.attn_model_list[1](src, src_time, seq, seq_time, seq_edge, missing)
            outputs.append(value)
        self.surrogate_calls += count
        return self.model.affinity_score(*outputs).reshape(-1).cpu().numpy()

    def predict(self, masks):
        return np.concatenate([self.approximate(masks[i:i+16]) for i in range(0, len(masks), 16)])


@torch.no_grad()
def explain(model, case):
    response = JointResponse(model, case)
    n = len(response.events)
    response.base = response.lower(())
    f0 = response.native(())
    singleton_logits, deltas = [], []
    for event in response.events:
        singleton_logits.append(response.native([event]))
        deltas.append(response.lower([event])-response.base)
    response.deltas = torch.stack(deltas)
    singleton_logits = np.asarray(singleton_logits)
    g0 = float(response.predict(np.zeros((1, n), dtype=bool))[0])
    gs = response.predict(np.eye(n, dtype=bool))
    base_error = abs(g0-f0)
    single_error = float(np.max(np.abs(gs-singleton_logits)))
    if max(base_error, single_error) > 1e-5:
        raise RuntimeError(f"Native surrogate identity failed: baseline={base_error}, singleton={single_error}")
    calibration = (singleton_logits-f0)-(gs-g0)
    selected = np.zeros(n, dtype=bool)
    chosen_logits, order = [], []
    sign = 1 if f0 > 0 else -1
    for _ in range(case["qiea_budget"]):
        remaining = np.flatnonzero(~selected)
        proposals = np.repeat(selected[None], len(remaining), axis=0)
        proposals[np.arange(len(remaining)), remaining] = True
        predictions = response.predict(proposals) + (f0-g0) + proposals @ calibration
        best = int(np.argmax(sign*(f0-predictions)))
        selected[remaining[best]] = True
        order.append(int(response.events[remaining[best]]))
        chosen_logits.append(float(predictions[best]))
    # At-most budget: choose the best prefix INCLUDING no deletion. This is
    # based solely on surrogate predictions, before joint native evaluation.
    effects = sign*(f0-np.asarray([f0, *chosen_logits]))
    best_size = int(np.argmax(effects))
    deleted = order[:best_size]
    audit = {"variant": "qiea_native_joint_response_directional_v1",
             "native_full_calls_for_selection": response.native_full_calls,
             "native_first_layer_batch_calls": response.partial_calls,
             "first_layer_context_count": len(response.contexts),
             "surrogate_top_layer_instances": response.surrogate_calls,
             "baseline_identity_error": base_error, "singleton_identity_max_error": single_error,
             "original_logit": f0, "singleton_logits": singleton_logits.tolist(),
             "prefix_surrogate_logits": chosen_logits, "greedy_order": order,
             "chosen_prefix_size": best_size}
    return sorted(map(int, deleted)), audit
