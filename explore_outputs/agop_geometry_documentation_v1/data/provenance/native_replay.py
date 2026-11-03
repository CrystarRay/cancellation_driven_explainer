"""Unmodified MemExplainer model/attribution, with experiment I/O only."""
import ast
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SOURCE = Path('/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/sources/MemExplainer')
sys.path.insert(0, str(SOURCE))
from model.tgn import TGN
from utils.utils import NeighborFinder
from utils.linkdata_processing import compute_time_statistics
from utils import attribution as attribution_debug_module


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def allclose_same_dtype(left, right, **kwargs):
    return torch.allclose(left, right.to(left), **kwargs)


class FilteredFinder:
    def __init__(self, base, kept):
        self.base = base
        self.kept = np.asarray(sorted(kept), dtype=np.int64)
        self.uniform = False

    def find_before(self, node, timestamp):
        n, e, t = self.base.find_before(node, timestamp)
        keep = np.isin(e, self.kept)
        return n[keep], e[keep], t[keep]

    def get_temporal_neighbor(self, *args, **kwargs):
        return NeighborFinder.get_temporal_neighbor(self, *args, **kwargs)


class Host:
    def __init__(self, checkpoint=None, stop=138000):
        torch.set_num_threads(1)
        self.events = pd.read_csv(HERE/'data/ml_wikipedia.csv')
        nf = np.load(HERE/'data/ml_wikipedia_node.npy')
        ef = np.load(HERE/'data/ml_wikipedia.npy')
        self.stop = stop
        past = self.events.iloc[:stop]
        adj = [[] for _ in nf]
        for row in past.itertuples():
            adj[row.u].append((row.i, row.idx, row.ts))
            adj[row.i].append((row.u, row.idx, row.ts))
        self.finder = NeighborFinder(adj, uniform=False)
        means = compute_time_statistics(self.events.u.to_numpy(), self.events.i.to_numpy(), self.events.ts.to_numpy())
        torch.manual_seed(0)
        self.model = TGN(self.finder, nf, ef, torch.device('cpu'), n_layers=1, n_heads=2,
            dropout=.1, use_memory=True, memory_update_at_start=True, message_dimension=100,
            memory_dimension=172, embedding_module_type='graph_sum', message_function='identity',
            n_neighbors=10, aggregator_type='last', memory_updater_type='gru',
            mean_time_shift_src=means[0], std_time_shift_src=means[1],
            mean_time_shift_dst=means[2], std_time_shift_dst=means[3])
        if checkpoint:
            self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False), strict=True)
        self.model.eval()
        self.reset()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def reset(self):
        m = self.model
        m.memory.__init_memory__()
        m.double()
        for attr in ('node_raw_features', 'edge_raw_features', 'node_raw_embed', 'edge_raw_embed'):
            setattr(m, attr, getattr(m, attr).double())
        m.embedding_module.node_features = m.node_raw_features
        m.embedding_module.edge_features = m.edge_raw_features
        m.forbidden_memory_update = False

    def batch(self, frame, dictionaries=None):
        m = self.model
        src, dst, ts, ids = (frame[k].to_numpy() for k in ('u','i','ts','idx'))
        args = (src, dst, dst.copy(), ts, ids)
        if dictionaries is None:
            return m.compute_temporal_embeddings_without_contributions(*args, n_neighbors=10)
        return m.compute_temporal_embeddings(*args, *dictionaries, n_neighbors=10)

    def effective_memory(self):
        return self.model.get_updated_memory_without_contribution(
            list(range(self.model.n_nodes)), self.model.memory.messages)

    def message_step(self, frame, dictionaries=None, record_nodes=None):
        """Same native state update, skipping unused embedding calculations.

        Identity messages consume raw memory, edge/time features only. Qualification
        compares this path to the full original forward/update method.
        """
        m = self.model
        assert m.memory_update_at_start and not m.use_source_embedding_in_message
        assert not m.use_destination_embedding_in_message and not m.dyrep
        if dictionaries is not None:
            # Inactive nodes' input state and pending message have not changed.
            # Reusing their previously recorded attribution is exact memoization.
            nodes=list(range(m.n_nodes)) if record_nodes is None else sorted(record_nodes)
            m.get_updated_memory(nodes, m.memory.messages, *dictionaries)
        src, dst, ts, ids = (frame[k].to_numpy() for k in ('u','i','ts','idx'))
        positive = np.concatenate([src,dst])
        m.update_memory(positive, m.memory.messages)
        m.memory.clear_messages(positive)
        us, sm = m.get_raw_messages(src,None,dst,None,ts,ids)
        ud, dm = m.get_raw_messages(dst,None,src,None,ts,ids)
        m.memory.store_raw_messages(us,sm)
        m.memory.store_raw_messages(ud,dm)

    def replay_selected(self, selected, native=False):
        self.reset()
        ids = np.array(sorted(selected), dtype=np.int64)
        assert (ids>0).all() and (ids<=self.stop).all()
        # Dataset event IDs are one-based contiguous row indices, checked once.
        assert np.array_equal(self.events['idx'].to_numpy(), np.arange(1,len(self.events)+1))
        if len(ids):
            frame = self.events.iloc[ids-1]
            for _,batch in frame.groupby((frame['idx']-1)//100, sort=True):
                if native:
                    self.batch(batch)
                else:
                    self.message_step(batch)
        return self.effective_memory()[0]

    def logit(self, case, memory=None):
        m = self.model
        if memory is None:
            memory, _ = self.effective_memory()
        nodes = np.array([case['source'], case['destination'], case['destination']])
        times = np.full(3, case['timestamp'])
        embeds = m.embedding_module.compute_embedding_original(memory, nodes, times, 1, n_neighbors=10)
        return m.affinity_score(embeds[:1], embeds[1:2]).reshape(())

    @contextmanager
    def selected_neighbors(self, kept):
        self.model.set_neighbor_finder(FilteredFinder(self.finder, kept))
        try:
            yield
        finally:
            self.model.set_neighbor_finder(self.finder)


def native_attribute(host, case, dictionaries, batch_outputs=None, batch_cases=None, target_idx=0):
    """Execute the original script's per-query attribution body verbatim.

    No LRP, normalization, tracing, model, or attribution-objective changes.
    The script's top-level training-data loop and selection/evaluation are outside
    this function so held-out queries and shared budgets can be supplied.
    """
    m = host.model
    m.forbidden_memory_update = True
    batch_cases=[case] if batch_cases is None else batch_cases
    source_nodes = np.array([c['source'] for c in batch_cases])
    destination_nodes = np.array([c['destination'] for c in batch_cases])
    outputs = batch_outputs
    if outputs is None:
        outputs=m.compute_temporal_embeddings(source_nodes, destination_nodes, destination_nodes.copy(),
            np.array([c['timestamp'] for c in batch_cases]),np.array([c['event'] for c in batch_cases]),
            *dictionaries,n_neighbors=10)
    names = ['source_node_embedding','destination_node_embedding','negative_node_embedding',
             'C_memory_features','C_neighbor_memory_features','temporal_edge_contributions',
             'sample_neighbors','sample_neighbor_edgeidx']
    script = (SOURCE/'explain_link_prediction.py').read_text()
    begin = script.index('        target_source_node = sources_batch[target_idx].item()')
    end = script.index('        selection_specs = []', begin)
    body = textwrap.dedent(script[begin:end])
    saved = HERE/'original_attribution_body.py.txt'
    if not saved.exists():
        saved.write_text(body)
    else:
        assert saved.read_text() == body
    env = dict(zip(names, outputs))
    env.update(tgn=m, sources_batch=source_nodes, destinations_batch=destination_nodes,
        target_idx=target_idx, message_dict=dictionaries[0], max_depth=5,
        backtrace_child_prune_ratio=1.0, args=SimpleNamespace(verbose_debug=False),
        torch=torch, EXPLAIN_DTYPE=torch.float64, allclose_same_dtype=allclose_same_dtype,
        attribution_debug_module=attribution_debug_module)
    exec(compile(body, str(saved), 'exec'), env)
    z = float(env['output'][target_idx].reshape(()))
    scores = {int(e):float(v.reshape(())) for e,v in env['final_edge_contributions'].items()}
    return z, scores, {'logit_conservation_error': sum(scores.values())-z,
                      'including_padding_conservation_error':float(env['final_edge_sum'].reshape(()))-z,
                      'padding_contribution':float(env['final_edge_sum'].reshape(()))-sum(scores.values()),
                      'decoder_forward_error': z-float(host.logit(case)),
                      'n_candidates':len(scores)}
