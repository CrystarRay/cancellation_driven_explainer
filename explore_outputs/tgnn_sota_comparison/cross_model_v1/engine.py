"""Native host loader and TGN-specific response adapter. Frozen sources untouched."""
from pathlib import Path
import sys
import numpy as np
import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'qiea_native'), str(HERE.parent / 'combination_v1')]
from common import SOURCE, bootstrap, inputs, load as load_tgat, sha256, write_json
from ours import JointResponse


def load(dataset, backbone):
    if backbone == 'tgat':
        return load_tgat(dataset)
    bootstrap()
    from dataset.tg_dataset import load_tg_dataset
    from dataset.utils_dataset import construct_tgat_neighbor_finder
    from TGNNmodels.xgraph.models.ext.tgn.model.tgn import TGN
    from TGNNmodels.xgraph.models.ext.tgn.utils.data_processing import compute_time_statistics
    from Xmethods.codes.tgnnexplainer.method.other_baselines_tg_for_pg import PGExplainerExt
    directory = SOURCE / 'Xmethods/config'
    cfg = OmegaConf.load(directory / 'config.yaml')
    del cfg.defaults
    cfg.models = OmegaConf.load(directory / 'models/tgn.yaml')
    cfg.datasets = OmegaConf.load(directory / f'datasets/{dataset}.yaml')
    cfg.explainers = OmegaConf.load(directory / 'explainers/pg_explainer_tg.yaml')
    cfg.models.param = cfg.models.param[dataset]
    cfg.explainers.param = cfg.explainers.param[dataset]
    cfg.explainers.use_gpu = False
    cfg.factual, cfg.existed, cfg.device_id = 0, 1, 0
    events, edges, nodes = load_tg_dataset(dataset)
    msrc, ssrc, mdst, sdst = compute_time_statistics(events.u.values, events.i.values, events.ts.values)
    p = cfg.models.param
    model = TGN(construct_tgat_neighbor_finder(events), nodes, edges, device=torch.device('cpu'),
        n_layers=p.num_layers, n_heads=p.num_heads, dropout=p.dropout,
        use_memory=True, forbidden_memory_update=True, memory_update_at_start=False,
        message_dimension=p.message_dimension, memory_dimension=p.memory_dimension,
        embedding_module_type='graph_attention', message_function='identity',
        mean_time_shift_src=msrc, std_time_shift_src=ssrc,
        mean_time_shift_dst=mdst, std_time_shift_dst=sdst,
        n_neighbors=p.num_neighbors, aggregator_type='last', memory_updater_type='gru',
        use_destination_embedding_in_message=False, use_source_embedding_in_message=False, dyrep=False)
    checkpoint = SOURCE / f'TGNNmodels/xgraph/models/checkpoints/tgn_{dataset}_best.pth'
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    e = cfg.explainers.param
    explainer = PGExplainerExt(model, 'tgn', 'pg_explainer_tg', dataset, events, e.explanation_level,
        device=torch.device('cpu'), results_dir=str(HERE / 'unused_results'),
        explainer_ckpt_dir=str(SOURCE / 'TGNNmodels/xgraph/explainer_ckpts'),
        train_epochs=e.train_epochs, reg_coefs=e.reg_coefs, batch_size=e.batch_size,
        lr=e.lr, debug_mode=False, verbose=False)
    return cfg, events, model, explainer, checkpoint


class TGATResponse(JointResponse):
    def lower(self, deleted):
        # Root-query times originate in the CSV (float64); recursive neighbor
        # times originate in the native finder (float32). Preserve both paths.
        self.partial_calls += 2
        self.model.atten_weights_list = []
        roots = self.model.tem_conv(self.context_nodes[:2], self.context_times[:2], 1,
                                   edge_idx_preserve_list=self.kept(deleted))
        neighbors = self.model.tem_conv(self.context_nodes[2:], self.context_times[2:].astype(np.float32), 1,
                                       edge_idx_preserve_list=self.kept(deleted))
        return torch.cat([roots, neighbors]).detach()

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
            delta = torch.as_tensor(np.full(time_rows[:, side].shape, self.timestamp, dtype=np.float64)-time_rows[:, side], dtype=torch.float32, device=self.device)
            seq_time = self.model.time_encoder(delta)
            seq_edge = self.model.edge_raw_embed[edge_rows[:, side]]
            missing = torch.as_tensor(node_rows[:, side] == 0, device=self.device)
            value, _ = self.model.attn_model_list[1](src, src_time, seq, seq_time, seq_edge, missing)
            outputs.append(value)
        self.surrogate_calls += count
        return self.model.affinity_score(*outputs).reshape(-1).cpu().numpy()



class TGNResponse(JointResponse):
    """Superpose native first-layer responses in the original 3*K batch slots.

    Native TGN repeats masks by head rather than interleaving by example. Its
    lower embeddings consequently depend on batch layout. Keep this behavior,
    including the dummy negative root; do not silently repair the backbone.
    """
    def __init__(self, model, case):
        assert model.num_layers == 2 and model.forbidden_memory_update and not model.memory_update_at_start
        self.model, self.case = model, case
        self.events = np.asarray(case['candidates'], dtype=np.int64)
        self.root_nodes = np.array([*map(int, case['target'][:2]), 0])
        self.timestamp = float(case['target'][2])
        self.root_times = np.full(3, self.timestamp)
        self.device = model.device
        self.contexts = [(root, slot) for root in range(3) for slot in range(model.num_neighbors)]
        self.native_full_calls = self.partial_calls = self.surrogate_calls = 0
        self.memory = model.memory.memory.detach()

    def lower(self, deleted):
        self.partial_calls += 1
        nodes, _, times = self.neighbors(deleted)
        emb = self.model.embedding_module
        emb.atten_weights_list = []
        return emb.compute_embedding(self.memory, nodes.ravel(), times.ravel(), 1,
            n_neighbors=self.model.num_neighbors, edge_idx_preserve_list=self.kept(deleted)).detach()

    def approximate(self, masks):
        masks = np.asarray(masks, dtype=bool)
        b, k = len(masks), self.model.num_neighbors
        weights = torch.as_tensor(masks, dtype=self.base.dtype)
        states = (self.base[None] + torch.einsum('bn,ncd->bcd', weights, self.deltas)).reshape(b*3, k, -1)
        rows = [self.neighbors(self.events[m]) for m in masks]
        edges = torch.tensor(np.array([r[1] for r in rows]), dtype=torch.long)
        time_rows = np.array([r[2] for r in rows])
        times = torch.tensor(np.full(time_rows.shape, self.timestamp, dtype=np.float64)-time_rows, dtype=torch.float32)
        emb = self.model.embedding_module
        layer = emb.attention_models[1]
        source = (emb.node_features[self.root_nodes] + self.memory[self.root_nodes]).repeat(b, 1)
        source_times = emb.time_encoder(torch.zeros(b*3, 1))
        neighbor_times = emb.time_encoder(times.reshape(b*3, k))
        edge_features = emb.edge_features[edges.reshape(b*3, k)]
        query = torch.cat([source[:, None], source_times], dim=2).permute(1, 0, 2)
        key = torch.cat([states, edge_features, neighbor_times], dim=2).permute(1, 0, 2)
        native_masks = torch.zeros_like(edges, dtype=torch.float32).masked_fill(edges == 0, -1e10)
        # Each proposal independently reproduces native repeat(n_head,1,1).
        attn_mask = torch.stack([m[:, None].repeat(layer.n_head, 1, 1) for m in native_masks]).reshape(b*3*layer.n_head, 1, k)
        value, _ = layer.multi_head_target(query=query, key=key, value=key, attn_mask=attn_mask)
        value = layer.merger(value.squeeze(0), source).reshape(b, 3, -1)
        self.surrogate_calls += b
        return self.model.affinity_score(value[:, 0], value[:, 1]).reshape(-1).cpu().numpy()


def response_for(model, case):
    return TGNResponse(model, case) if hasattr(model, 'embedding_module') else TGATResponse(model, case)
