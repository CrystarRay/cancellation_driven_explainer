"""Native-valued, differentiable TGN memory replay for a fixed checkpoint."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'agop_validation_v1'))
from hosts import Host, TGN_SOURCE
sys.path.insert(0, str(HERE.parent / 'agop_tgn_completion_v1'))
from correction_v2 import FullMaskGradient

SEED = 20261031
HORIZONS = (1, 2, 4, 8, 16)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    with Path(path).open('x') as file:
        json.dump(obj, file, indent=2, allow_nan=False)
        file.write('\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


class Replay:
    def __init__(self):
        self.host = Host('wikipedia', 'tgn')
        self.model = self.host.model
        self.events = self.host.data.events
        self.model.eval()
        assert not self.model.memory_update_at_start
        assert not self.model.use_source_embedding_in_message
        assert not self.model.use_destination_embedding_in_message
        assert not self.model.dyrep
        self.batches = {}

    @contextmanager
    def bind(self, memory, last_update):
        container = self.model.memory
        old_m, old_t = container._parameters['memory'], container._parameters['last_update']
        old_messages = container.messages
        old_forbidden = self.model.forbidden_memory_update
        container._parameters['memory'] = memory
        container._parameters['last_update'] = last_update
        container.messages = defaultdict(list)
        self.model.forbidden_memory_update = True
        try:
            yield
        finally:
            container._parameters['memory'], container._parameters['last_update'] = old_m, old_t
            container.messages = old_messages
            self.model.forbidden_memory_update = old_forbidden

    def batch(self, start):
        if start not in self.batches:
            e = self.events.iloc[start:start + 200]
            assert len(e) == 200
            self.batches[start] = tuple(e[column].to_numpy() for column in ('u', 'i', 'ts', 'idx'))
        return self.batches[start]

    def step(self, memory, last_update, start):
        """Skip embeddings unused by native raw messages; retain their exact calls."""
        source, destination, times, indices = self.batch(start)
        with self.bind(memory, last_update):
            us, sm = self.model.get_raw_messages(source, None, destination, None, times, indices)
            ud, dm = self.model.get_raw_messages(destination, None, source, None, times, indices)
            messages = defaultdict(list)
            for node in us:
                messages[node].extend(sm[node])
            for node in ud:
                messages[node].extend(dm[node])
            unique = np.unique(np.concatenate((us, ud)))
            ids, raw, ts = self.model.message_aggregator.aggregate(unique, messages)
            raw = self.model.message_function.compute_message(raw)
            ids = torch.as_tensor(ids, dtype=torch.long)
            assert bool((last_update[ids] <= ts).all())
            values = self.model.memory_updater.memory_updater(raw, memory[ids])
            return memory.index_copy(0, ids, values), last_update.index_copy(0, ids, ts)

    def native_step(self, memory, last_update, start):
        """Original full compute_temporal_embeddings, unmodified and no gradients."""
        source, destination, times, indices = self.batch(start)
        with torch.no_grad(), self.bind(memory.clone(), last_update.clone()):
            self.model.forbidden_memory_update = False
            self.model.embedding_module.atten_weights_list = []
            self.model.compute_temporal_embeddings(source, destination, np.zeros(len(source), dtype=np.int64),
                times, indices, n_neighbors=self.host.num_neighbors)
            state = self.model.memory
            assert sum(len(v) for v in state.messages.values()) == 0
            return state.memory.clone(), state.last_update.clone()

    def predict(self, memory, last_update, case, partner, timestamp, corrected=False):
        source, destination = ((case['node'], partner) if case['role'] == 'u' else (partner, case['node']))
        with self.bind(memory, last_update), (FullMaskGradient() if corrected else nullcontext()):
            return self.model.get_prob(np.array([source]), np.array([destination]),
                np.array([timestamp], dtype=np.float64), logit=True)[0].reshape(())

    def start(self, initial, node, vector):
        memory, last_update = initial['memory'], initial['last_update']
        return memory.index_copy(0, torch.tensor([node]), vector[None, :]), last_update

    def trajectory(self, initial, case, vector, max_horizon=16):
        memory, last = self.start(initial, case['node'], vector)
        stop_to_h = {s['stop']: int(h) for h, s in case['horizons'].items() if int(h) <= max_horizon}
        start = initial['cut']
        states = {}
        for offset in range(start, max(stop_to_h), 200):
            memory, last = self.step(memory, last, offset)
            if offset + 200 in stop_to_h:
                states[stop_to_h[offset + 200]] = (memory, last)
        return states

    def check(self):
        self.host.check_state()


def structural_plan():
    replay = Replay()
    events = replay.events
    cut = int(np.ceil(len(events) * .85 / 200) * 200)
    assert events.iloc[cut - 1].ts < events.iloc[cut].ts
    past = events.iloc[:cut]
    assert not (set(past.u) & set(past.i))
    eligible = []
    for role, other in (('u', 'i'), ('i', 'u')):
        universe = set(map(int, past[other].unique()))
        for node, group in past.groupby(role):
            neighbors = set(map(int, group[other]))
            if len(neighbors) < 64 or len(universe - neighbors) < 64:
                continue
            stops = []
            for offset in range(cut, min(cut + 20000, len(events) - 200), 200):
                if node in events.iloc[offset:offset + 200][role].values:
                    stops.append(offset + 200)
            if len(stops) < 16:
                continue
            if not all(events.iloc[stops[h - 1] - 1].ts < events.iloc[stops[h - 1]].ts for h in HORIZONS):
                continue
            rng = np.random.default_rng(SEED + int(node))
            yes = rng.choice(sorted(neighbors), 64, replace=False).tolist()
            no = rng.choice(sorted(universe - neighbors), 64, replace=False).tolist()
            case = {'node': int(node), 'role': role, 'historical_degree': len(neighbors),
                'fit_partners': yes[:32] + no[:32], 'test_partners': yes[32:] + no[32:],
                'fit_historical_neighbors': yes[:32], 'test_historical_neighbors': yes[32:],
                'horizons': {str(h): {'stop': stops[h - 1],
                    'timestamp': float((events.iloc[stops[h - 1] - 1].ts + events.iloc[stops[h - 1]].ts) / 2)} for h in HORIZONS}}
            assert not set(case['fit_partners']) & set(case['test_partners'])
            eligible.append(case)
    order = np.random.default_rng(SEED).permutation(len(eligible)).tolist()
    assert len(order) >= 6
    plan = {'seed': SEED, 'cut': cut, 'batch_size': 200, 'input_dimension': 172,
            'eligible_cases': eligible, 'case_permutation': order, 'smoke': eligible[order[0]],
            'cases': [eligible[i] for i in order[1:6]], 'checkpoint': str(replay.host.checkpoint),
            'checkpoint_sha256': replay.host.checkpoint_sha256,
            'assets': {key: {'path': replay.host.config['paths'][key], 'sha256': sha(replay.host.config['paths'][key])}
                       for key in ('events', 'node_features', 'edge_features', 'checkpoint')},
            'pca_nodes': {role: np.random.default_rng(SEED + i + 100).choice(
                sorted(map(int, past[role].unique())), 512, replace=False).tolist() for i, role in enumerate(('u', 'i'))},
            'environment': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__}}
    write(HERE / 'selection.json', plan)
    print(json.dumps({'cut': cut, 'eligible': len(eligible), 'smoke': plan['smoke']['node'],
                      'main_nodes': [c['node'] for c in plan['cases']]}), flush=True)


def build_initial():
    plan = read(HERE / 'selection.json')
    replay = Replay()
    memory = torch.zeros_like(replay.model.memory.memory)
    last = torch.zeros_like(replay.model.memory.last_update)
    checks = []
    selected = {0, 200, 400, plan['cut'] - 600, plan['cut'] - 400, plan['cut'] - 200}
    start = time.perf_counter()
    with torch.no_grad():
        for offset in range(0, plan['cut'], 200):
            proposed, updated = replay.step(memory, last, offset)
            if offset in selected:
                native, native_t = replay.native_step(memory, last, offset)
                error = float((native - proposed).abs().max())
                assert error == 0 and torch.equal(native_t, updated)
                checks.append({'batch_start': offset, 'max_memory_error': error, 'timestamps_exact': True})
            memory, last = proposed, updated
            if (offset + 200) % 20000 == 0:
                print(json.dumps({'prefix_events': offset + 200, 'seconds': time.perf_counter() - start}), flush=True)
    replay.check()
    torch.save({'memory': memory, 'last_update': last, 'cut': plan['cut']}, HERE / 'initial.pt')
    write(HERE / 'prefix_audit.json', {'passed': True, 'native_full_batch_checks': checks,
          'seconds': time.perf_counter() - start, 'selection_sha256': sha(HERE / 'selection.json'),
          'initial_sha256': sha(HERE / 'initial.pt'), 'shortcut': 'only omit attention embeddings unused by native raw messages'})
    print(json.dumps({'prefix_complete': True, 'seconds': time.perf_counter() - start}), flush=True)


if __name__ == '__main__':
    {'prepare': structural_plan, 'prefix': build_initial}[sys.argv[1]]()
