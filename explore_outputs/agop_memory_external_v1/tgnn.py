"""Official MCTS with a conditional-panel native replay reward adapter."""
import json
import argparse
from pathlib import Path
import random
import sys
import time
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'agop_memory_event_bridge_v1'))
from bridge import Pilot, read, write, sha
sys.path.insert(0, '/home/chenruizhang/projects/LLM_Counterfactual_for_gnn/T-GNNExplainer')
from tgnnexplainer.xgraph.method.subgraphx_tg import MCTS
from tgnnexplainer.xgraph.method.other_baselines_tg import _create_explainer_input
from tgnnexplainer.xgraph.evaluation.metrics_tg_utils import fidelity_inv_tg

NAV = Path('/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/sources/QIEA-TGX-native/TGNNmodels/xgraph/explainer_ckpts/tgn_wikipedia_pg_explainer_tg_expl_ckpt.pt')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reward',choices=['signed','kl'],default='signed')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    p = Pilot()
    cases = read(HERE / 'FIXTURE.json')['cases']
    out = HERE / ('tgnn' if args.reward=='signed' else 'tgnn_kl')
    out.mkdir(exist_ok=True)
    nav = torch.nn.Sequential(torch.nn.Linear(1376, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
    nav.load_state_dict(torch.load(NAV, map_location='cpu', weights_only=True), strict=True)
    nav.eval()
    full = p.state()
    for qi, c in enumerate(cases):
        target = out / f"{c['source']}_{c['destination']}.json"
        if target.exists():
            continue
        before = dict(p.counts); t = time.perf_counter()
        original = float(p.value(c, full))
        history = p.events.iloc[:p.stop][['u', 'i', 'ts', 'idx']].rename(columns={'idx': 'e_idx'})
        history = history[['u', 'i', 'ts', 'e_idx']].copy()
        query = pd.DataFrame([{'u': c['source'], 'i': c['destination'], 'ts': p.timestamp, 'e_idx': 0}])
        navigator_events = pd.concat([history, query], ignore_index=True)
        with torch.no_grad():
            # event_idx=0 selects the appended last row and feature padding row 0.
            inputs = _create_explainer_input(p.model, 'tgn', navigator_events,
                       candidate_events=c['events'], event_idx=0, device='cpu')
            weights = nav(inputs).flatten().numpy().astype(float)
        visited = {}
        def reward(retained, target_index):
            key = tuple(sorted(retained))
            if key not in visited:
                dropped = sorted(set(c['events']) - set(key))
                z = float(p.value(c, p.state(dropped), dropped))
                value=float(fidelity_inv_tg(original,z)) if args.reward=='signed' else -float(
                    np.logaddexp(0.,z)-np.logaddexp(0.,original)-(z-original)/(1+np.exp(-original)))
                visited[key] = {'logit': z, 'reward': value}
            return visited[key]['reward']
        mcts = MCTS(history, candidate_events=c['events'], base_events=[],
                    candidate_initial_weights=dict(zip(c['events'], weights)),
                    event_idx=0, n_rollout=100, min_atoms=4, c_puct=10., score_func=reward)
        # Call the unchanged rollout directly to avoid the official progress wrapper's
        # verbose=False elapsed_time bug. This is the same 100-rollout search.
        for _ in range(100):
            mcts.mcts_rollout(mcts.root)
        selections = {}
        for k in (2, 4, 6):
            nodes = [n for n in mcts.state_map.values() if len(n.coalition) == k]
            assert nodes
            best = min(nodes, key=lambda n: (-n.P, tuple(sorted(n.coalition))))
            selections[str(k)] = sorted(best.coalition)
        method='tgnnexplainer_mcts_replay' if args.reward=='signed' else 'tgnnexplainer_mcts_kl_adapted'
        write(target, {'case': c, 'method': method, 'selections': selections,
              'original': original, 'navigator_weights': weights.tolist(), 'rollouts':100,
              'visited': [{'retained':list(k), **v} for k,v in sorted(visited.items())],
              'seconds':time.perf_counter()-t,
              'calls':{k:v-before.get(k,0) for k,v in p.counts.items()}, 'navigator_sha256':sha(NAV)})
        print(json.dumps({'done':qi+1, 'query':target.stem, 'visited':len(visited),
                          'seconds':time.perf_counter()-t}), flush=True)

if __name__ == '__main__':
    main()
