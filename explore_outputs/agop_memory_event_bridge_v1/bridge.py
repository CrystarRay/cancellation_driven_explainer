"""Conditional event-retention diagnostic using query-time memory geometry."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'agop_memory_geometry_v1'
sys.path.insert(0, str(PARENT))
from core import Replay, FullMaskGradient, sha
from sampling_cliff.schemas import TargetEvent
from sampling_cliff.trace import trace_receptive_field
from sampling_cliff.model import build_neighbor_finder

SEED = 20261102
BUDGETS = (2, 4, 6)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


class FilteredFinder:
    """Use the native sampling routine, filtering history BEFORE sampling."""
    def __init__(self, base, dropped, maximum_event):
        self.base = base
        self.dropped = np.asarray(sorted(dropped), dtype=np.int64)
        self.maximum_event = maximum_event
        self.uniform = base.uniform

    def find_before(self, node, timestamp):
        nodes, edges, times = self.base.find_before(node, timestamp)
        keep = edges <= self.maximum_event
        if len(self.dropped):
            keep &= ~np.isin(edges, self.dropped)
        return nodes[keep], edges[keep], times[keep]

    def get_temporal_neighbor(self, *args, **kwargs):
        return type(self.base).get_temporal_neighbor(self, *args, **kwargs)


class Pilot:
    def __init__(self):
        self.replay = Replay()
        self.model = self.replay.model
        self.initial = torch.load(PARENT / 'initial.pt', weights_only=False)
        self.start = int(self.initial['cut'])
        self.stop = self.start + 2000
        self.events = self.replay.events
        assert self.events.iloc[self.stop - 1].ts < self.events.iloc[self.stop].ts
        self.timestamp = float((self.events.iloc[self.stop - 1].ts + self.events.iloc[self.stop].ts) / 2)
        self.maximum_event = int(self.events.iloc[self.stop - 1]['idx'])
        window = self.events.iloc[self.start:self.stop]
        self.rows = np.unique(np.concatenate((window.u, window.i))).astype(np.int64)
        self.counts = defaultdict(int)

    @contextmanager
    def finder(self, dropped):
        base = self.replay.host.neighbor_finder
        self.model.set_neighbor_finder(FilteredFinder(base, dropped, self.maximum_event))
        try:
            yield
        finally:
            self.model.set_neighbor_finder(base)

    def state(self, dropped=(), native=False):
        memory = self.initial['memory'].clone()
        last = self.initial['last_update'].clone()
        with torch.no_grad(), self.finder(dropped):
            for offset in range(self.start, self.stop, 200):
                batch = self.events.iloc[offset:offset + 200]
                batch = batch.loc[~batch['idx'].isin(dropped)]
                if batch.empty:
                    continue
                src, dst, ts, ids = (batch[c].to_numpy() for c in ('u', 'i', 'ts', 'idx'))
                self.counts['native_replay_batches' if native else 'replay_batches'] += 1
                with self.replay.bind(memory, last):
                    if native:
                        self.model.forbidden_memory_update = False
                        self.model.embedding_module.atten_weights_list = []
                        self.model.compute_temporal_embeddings(src, dst, np.zeros(len(src), dtype=np.int64),
                            ts, ids, n_neighbors=self.replay.host.num_neighbors)
                        memory = self.model.memory.memory.clone()
                        last = self.model.memory.last_update.clone()
                        assert sum(map(len, self.model.memory.messages.values())) == 0
                    else:
                        us, sm = self.model.get_raw_messages(src, None, dst, None, ts, ids)
                        ud, dm = self.model.get_raw_messages(dst, None, src, None, ts, ids)
                        messages = defaultdict(list)
                        for node in us:
                            messages[node].extend(sm[node])
                        for node in ud:
                            messages[node].extend(dm[node])
                        unique = np.unique(np.concatenate((us, ud)))
                        nodes, raw, updated = self.model.message_aggregator.aggregate(unique, messages)
                        raw = self.model.message_function.compute_message(raw)
                        nodes = torch.as_tensor(nodes, dtype=torch.long)
                        assert bool((last[nodes] <= updated).all())
                        values = self.model.memory_updater.memory_updater(raw, memory[nodes])
                        memory = memory.index_copy(0, nodes, values)
                        last = last.index_copy(0, nodes, updated)
        return memory, last

    def value(self, case, state, dropped=(), grad=False):
        memory, last = state
        context = FullMaskGradient() if grad else torch.no_grad()
        with self.finder(dropped), self.replay.bind(memory, last), context:
            self.model.embedding_module.atten_weights_list = []
            value = self.model.get_prob(np.array([case['source']]), np.array([case['destination']]),
                np.array([self.timestamp]), logit=True)[0].reshape(())
            self.counts['gradient_forwards' if grad else 'native_query_forwards'] += 1
        return value

    def gradient(self, case, state, dropped=()):
        memory, last = state
        x = memory[self.rows].clone().requires_grad_(True)
        bound = memory.index_copy(0, torch.as_tensor(self.rows), x)
        native = float(self.value(case, state, dropped))
        value = self.value(case, (bound, last), dropped, grad=True)
        assert float(value.detach()) == native
        g = torch.autograd.grad(value, x)[0].detach().numpy().astype(np.float64).reshape(-1)
        self.counts['backwards'] += 1
        assert np.isfinite(g).all()
        return native, g

    def panel(self, anchor, partner, role):
        source, destination = (anchor, partner) if role == 'u' else (partner, anchor)
        target = TargetEvent(-1, source, destination, self.timestamp)
        finder = FilteredFinder(self.replay.host.neighbor_finder, (), self.maximum_event)
        trace = trace_receptive_field(finder, target, num_layers=2, num_neighbors=10, recurse_source=False)
        direct = {r.event_id for r in trace}
        nodes = {source, destination} | {r.neighbor_node for r in trace} | {r.query_node for r in trace}
        window = self.events.iloc[self.start:self.stop]
        eligible = window.loc[window.u.isin(nodes) | window.i.isin(nodes)]
        ids = list(map(int, eligible['idx']))
        direct_recent = [i for i in ids[::-1] if i in direct]
        other_recent = [i for i in ids[::-1] if i not in direct]
        chosen = direct_recent[:4] + other_recent[:4]
        chosen += [i for i in ids[::-1] if i not in chosen][:8 - len(chosen)]
        if len(chosen) != 8:
            return None
        return {'anchor': anchor, 'partner': partner, 'role': role, 'source': source,
                'destination': destination, 'timestamp': self.timestamp,
                'events': sorted(chosen), 'direct_event_count': len(set(chosen) & direct),
                'eligible_count': len(ids), 'read_node_count': len(nodes)}


def prepare():
    pilot = Pilot()
    old = read(PARENT / 'selection.json')
    past = pilot.events.iloc[:pilot.stop]
    cases, smoke = [], None
    exclusions = []
    for is_smoke, old_case in [(True, old['smoke'])] + [(False, x) for x in old['cases']]:
        node, role = int(old_case['node']), old_case['role']
        other = 'i' if role == 'u' else 'u'
        neighbors = set(map(int, past.loc[past[role] == node, other]))
        universe = set(map(int, past[other]))
        for kind, pool in [('historical_neighbor', neighbors), ('historical_nonneighbor', universe - neighbors)]:
            rng = np.random.default_rng(SEED + node + (0 if kind == 'historical_neighbor' else 100000))
            accepted = 0
            for partner in rng.permutation(sorted(pool)):
                case = pilot.panel(node, int(partner), role)
                if case is None:
                    exclusions.append({'node': node, 'partner': int(partner), 'reason': 'fewer_than_8_structural_events'})
                    continue
                case['partner_kind'] = kind
                case['id'] = f'{node}_{int(partner)}'
                if is_smoke:
                    smoke = case
                    break
                cases.append(case)
                accepted += 1
                if accepted == 2:
                    break
            if is_smoke:
                break
            assert accepted == 2
    assert len(cases) == 20 and smoke is not None
    plan = {'seed': SEED, 'start': pilot.start, 'stop': pilot.stop, 'timestamp': pilot.timestamp,
            'memory_rows': pilot.rows.tolist(), 'dimension': len(pilot.rows) * 172,
            'budgets': BUDGETS, 'primary_budget': 4, 'primary_method': 'agop_rank8',
            'cases': cases, 'smoke': smoke, 'structural_exclusions': exclusions,
            'checkpoint': str(pilot.replay.host.checkpoint), 'checkpoint_sha256': pilot.replay.host.checkpoint_sha256,
            'initial_sha256': sha(PARENT / 'initial.pt'), 'plan_sha256': sha(HERE / 'PLAN.md'),
            'source_sha256': sha(Path(__file__)), 'torch': torch.__version__, 'numpy': np.__version__}
    write(HERE / 'PROTOCOL.json', plan)
    print(json.dumps({'cases': len(cases), 'smoke': smoke['id'], 'dimension': plan['dimension'],
                      'panels': [c['direct_event_count'] for c in cases]}), flush=True)


def all_removed(n=8):
    return np.array([[int(bool(mask & (1 << j))) for j in range(n)] for mask in range(1 << n)], dtype=np.float64)


def memory_modes(g, rank):
    """Right singular vectors from a small Gram matrix; same as full AGOP eigh."""
    values, left = np.linalg.eigh(g @ g.T)
    order = np.argsort(values)[::-1]
    values, left = values[order].clip(0), left[:, order]
    good = values > max(values[0], 1e-300) * 1e-12
    r = min(rank, int(good.sum()))
    u = (g.T @ left[:, :r]) / np.sqrt(values[:r])[None, :]
    # Small Gram eigenvalues amplify roundoff; QR preserves the selected span.
    u = np.linalg.qr(u, mode='reduced')[0]
    np.testing.assert_allclose(u.T @ u, np.eye(r), atol=2e-8, rtol=2e-8)
    return u, values / len(g)


def scores(g, delta, direct):
    removed = all_removed()
    response = delta @ g.T + direct[:, None]
    full = np.mean((removed @ response) ** 2, axis=1)
    result = {'agop_full': full, 'mean_joint': (removed @ response.mean(1)) ** 2,
              'single_joint': (removed @ response[:, 0]) ** 2,
              'read_context_only': (removed @ direct) ** 2,
              'mean_abs_event': removed @ np.abs(response).mean(1),
              'rms_event': removed @ np.sqrt(np.mean(response ** 2, axis=1))}
    metric_diag = np.mean(g ** 2, axis=0)
    event_gram = (delta * metric_diag) @ delta.T
    result['memory_diagonal'] = np.einsum('bi,ij,bj->b', removed, event_gram, removed) + (removed @ direct) ** 2
    eigenvalues = None
    for rank in (1, 8):
        u, eigenvalues = memory_modes(g, rank)
        low = (delta @ u) @ (g @ u).T + direct[:, None]
        result[f'agop_rank{rank}'] = np.mean((removed @ low) ** 2, axis=1)
    assert all(np.isfinite(x).all() for x in result.values())
    return result, response, eigenvalues


def choose(score, budget, ids):
    removed = all_removed()
    masks = np.flatnonzero(removed.sum(1) == 8 - budget)
    return int(min(masks, key=lambda m: (float(score[m]), tuple(ids[j] for j in range(8) if not removed[m, j]))))


if __name__ == '__main__':
    {'prepare': prepare}[sys.argv[1]]()
