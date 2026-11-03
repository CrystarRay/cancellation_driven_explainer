"""Isolated official MemExplainer forward/state compatibility check."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SOURCE = Path('/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/sources/MemExplainer')
sys.path.insert(0, str(SOURCE))
from model.tgn import TGN
from utils.utils import NeighborFinder

def setup():
    torch.set_num_threads(1)
    f = torch.load(HERE/'fixture.pt', weights_only=False, map_location='cpu')
    events = pd.read_csv(HERE/'history.csv')
    cfg = f['config']['paths']
    nf = np.load(cfg['node_features']); ef = np.load(cfg['edge_features'])
    adj = [[] for _ in range(len(nf))]
    for row in events.itertuples():
        adj[row.u].append((row.i, row.idx, row.ts))
        adj[row.i].append((row.u, row.idx, row.ts))
    finder = NeighborFinder(adj, uniform=False)
    m = TGN(finder, nf, ef, torch.device('cpu'), n_layers=2, n_heads=2,
            dropout=.1, use_memory=True, memory_update_at_start=False,
            message_dimension=100, memory_dimension=172,
            embedding_module_type='graph_attention', message_function='identity',
            n_neighbors=10, aggregator_type='last', memory_updater_type='gru',
            forbidden_memory_update=True)
    result = m.load_state_dict(f['state_dict'], strict=False)
    assert not result.unexpected_keys
    assert all(k.startswith('embedding_module.custom_attention_models.') for k in result.missing_keys)
    # These are duplicate projections used only by the official attribution path.
    m.embedding_module._init_custom_attention_models()
    m.eval()
    return f, events, m

def bind(m, memory, last):
    m.memory.memory.data.copy_(memory)
    m.memory.last_update.data.copy_(last)

if __name__ == '__main__':
    f, events, m = setup()
    bind(m, f['full_memory'], f['full_last'])
    rows=[]
    with torch.no_grad():
        for c,z in zip(f['cases'][:3], f['logits'][:3]):
            a,b,_=m.compute_temporal_embeddings_without_contributions(
                np.array([c['source']]),np.array([c['destination']]),np.array([0]),
                np.array([f['timestamp']]),np.array([0]),n_neighbors=10)
            zm=float(m.affinity_score(a,b).reshape(()))
            rows.append({'case':c, 'native':z, 'memexplainer':zm, 'error':abs(z-zm)})
    result={'forward_parity':rows, 'max_error':max(x['error'] for x in rows)}
    (HERE/'MEM_SMOKE.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    assert result['max_error'] < 1e-5
