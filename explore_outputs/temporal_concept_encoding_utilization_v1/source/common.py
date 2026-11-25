"""Auditable float64 TGN training/readout and chronological replay."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import types

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'vendor'))
from graph import NeighborFinder
from tgn.model.tgn import TGN

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
ASSETS = Path('/home/chenruizhang/projects/new_direction_for_tgnn/assets/wikipedia')
CHECKPOINT = Path('/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/sources/QIEA-TGX-native/TGNNmodels/xgraph/models/checkpoints/tgn_wikipedia_best.pth')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


class Dataset:
    def __init__(self):
        self.events = pd.read_csv(ASSETS / 'events.csv')
        self.node = np.load(ASSETS / 'node_features.npy')
        self.edge = np.load(ASSETS / 'edge_features.npy')
        e = self.events
        assert np.all(np.diff(e.ts) >= 0)
        assert not set(e.u) & set(e.i), 'Vectorized last-message replay assumes bipartite IDs'
        v, t = np.quantile(e.ts, [.7, .85])
        nodes = set(e.u) | set(e.i)
        pool = sorted(set(e.loc[e.ts > v, 'u']) | set(e.loc[e.ts > v, 'i']))
        held = set(random.Random(2020).sample(pool, int(.1 * len(nodes))))
        self.train = e.loc[(e.ts <= v) & ~e.u.isin(held) & ~e.i.isin(held)].copy()
        self.val = e.loc[(e.ts > v) & (e.ts <= t)].copy()
        self.test = e.loc[e.ts > t].copy()
        self.train_finder = self.finder(self.train)
        # Validation never includes omitted inductive training edges or test edges.
        self.eval_finder = self.finder(pd.concat([self.train, self.val]))
        self.neg_pool = np.sort(self.train.i.unique())
        self.val_neg = self.negatives(self.val, np.random.default_rng(12345))
        self.val_batches = self.batches(self.val)
        self.train_batches = self.batches(self.train)
        self.eligible = np.zeros(len(self.val), dtype=bool)
        preceding = float(self.train.ts.max())
        for start in range(0, len(self.val), 200):
            end = min(start + 200, len(self.val))
            self.eligible[start:end] = self.val.ts.values[start:end] > preceding
            preceding = float(self.val.ts.values[end - 1])
        self.anchors = np.sort(np.random.default_rng(20261115).choice(np.flatnonzero(self.eligible), 256, replace=False))
        self.held = sorted(held)
        self.cut_times = [float(v), float(t)]

    def finder(self, frame):
        adj = [[] for _ in range(len(self.node))]
        for s, d, t, i in frame[['u', 'i', 'ts', 'idx']].itertuples(index=False, name=None):
            adj[s].append((d, i, t))
            adj[d].append((s, i, t))
        return NeighborFinder(adj, uniform=False)

    @staticmethod
    def batches(frame):
        return [tuple(frame.iloc[k:k+200][c].to_numpy() for c in ['u', 'i', 'ts', 'idx']) for k in range(0, len(frame), 200)]

    def negatives(self, frame, rng):
        neg = rng.choice(self.neg_pool, len(frame))
        bad = neg == frame.i.to_numpy()
        while bad.any():
            neg[bad] = rng.choice(self.neg_pool, bad.sum())
            bad = neg == frame.i.to_numpy()
        return neg


def build(data, device='cpu', seed=11):
    seed_all(seed)
    m = TGN(data.train_finder, data.node, data.edge, torch.device(device),
            n_layers=2, n_heads=2, dropout=.1, use_memory=True,
            memory_update_at_start=True, memory_dimension=172,
            message_dimension=100, message_function='identity',
            embedding_module_type='graph_attention', n_neighbors=10,
            aggregator_type='last', memory_updater_type='gru').double().to(device)
    return m


def weights(model):
    # Memory appears under multiple module aliases in the released state dict.
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if not k.endswith(('memory.memory', 'memory.last_update'))}


def load_weights(model, state):
    r = model.load_state_dict(state, strict=False)
    assert not r.unexpected_keys
    assert all(k.endswith(('memory.memory', 'memory.last_update')) for k in r.missing_keys)


def parameter_hash(model):
    h = hashlib.sha256()
    for k, v in weights(model).items():
        h.update(k.encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()


def empty(model):
    return (torch.zeros((model.n_nodes, 172), device=model.device),
            torch.zeros(model.n_nodes, device=model.device))


def replay_step(model, memory, last, batch):
    """Last-message GRU update, materialized after a chronological batch.

    Bipartite endpoints are disjoint. Select each endpoint's final event before
    computing raw messages; this equals native identity + last aggregation.
    """
    s, d, t, idx = batch
    ids = np.concatenate([s, d])
    partners = np.concatenate([d, s])
    times = np.concatenate([t, t])
    edges = np.concatenate([idx, idx])
    unique, rev = np.unique(ids[::-1], return_index=True)
    pos = len(ids) - 1 - rev
    it = torch.as_tensor(unique, device=model.device)
    jt = torch.as_tensor(partners[pos], device=model.device)
    tt = torch.as_tensor(times[pos], device=model.device)
    assert bool((last[it] <= tt).all())
    te = model.time_encoder((tt - last[it])[:, None]).squeeze(1)
    raw = torch.cat([memory[it], memory[jt], model.edge_raw_features[edges[pos]], te], dim=1)
    updated = model.memory_updater.memory_updater(raw, memory[it])
    return memory.index_copy(0, it, updated), last.index_copy(0, it, tt)


def logits(model, memory, sources, destinations, times):
    n = len(sources)
    model.embedding_module.atten_weights_list = []
    z = model.embedding_module.compute_embedding(memory,
        np.concatenate([sources, destinations]), np.concatenate([times, times]),
        n_layers=2, n_neighbors=10)
    return model.affinity_score(z[:n], z[n:]).reshape(-1)


def native_train_logits(model, batch, negative):
    s, d, t, idx = batch
    model.embedding_module.atten_weights_list = []
    a, b, c = model.compute_temporal_embeddings(s, d, negative, t, idx, n_neighbors=10)
    return model.affinity_score(torch.cat([a, a]), torch.cat([b, c])).reshape(-1)


def evaluate(model, data, collect=None):
    """Fresh replay for every snapshot; never mutates live training state."""
    model.eval()
    model.set_neighbor_finder(data.eval_finder)
    memory, last = empty(model)
    all_scores, batch_ap, batch_auc = [], [], []
    with torch.no_grad():
        for batch in data.train_batches:
            memory, last = replay_step(model, memory, last, batch)
        for bi, batch in enumerate(data.val_batches):
            s, d, t, idx = batch
            start = bi * 200
            n = len(s)
            eligible = data.eligible[start:start+n]
            assert float(last.max()) < float(t[eligible].min()) if eligible.any() else True
            if collect is not None:
                collect(start, memory, last, batch)
            neg = data.val_neg[start:start+n]
            pos = logits(model, memory, s, d, t).cpu().numpy()
            no = logits(model, memory, s, neg, t).cpu().numpy()
            score = np.concatenate([pos[eligible], no[eligible]])
            y = np.repeat([1, 0], eligible.sum())
            all_scores.append(np.column_stack([y, score]))
            if len(y):
                batch_ap.append(average_precision_score(y, score))
                batch_auc.append(roc_auc_score(y, score))
            memory, last = replay_step(model, memory, last, batch)
    scores = np.concatenate(all_scores)
    assert np.isfinite(scores).all()
    return dict(val_ap=float(average_precision_score(scores[:,0], scores[:,1])),
                val_auc=float(roc_auc_score(scores[:,0], scores[:,1])),
                prediction_loss=float(np.mean(np.logaddexp(0,scores[:,1])-scores[:,0]*scores[:,1])),
                mean_batch_ap=float(np.mean(batch_ap)), mean_batch_auc=float(np.mean(batch_auc)),
                eligible_anchors=int(data.eligible.sum()))


def gradient(model, memory, s, d, t, delta=None, need_grad=True):
    ids = torch.tensor([s, d], device=model.device)
    leaf = memory[ids].detach().clone().requires_grad_(need_grad)
    state = memory.index_copy(0, ids, leaf if delta is None else leaf + delta)
    f = logits(model, state, np.array([s]), np.array([d]), np.array([t]))[0]
    g = torch.autograd.grad(f, leaf)[0] if need_grad else None
    return f.detach(), None if g is None else g.detach(), leaf.detach()
