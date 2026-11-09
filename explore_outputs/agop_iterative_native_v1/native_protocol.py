"""Original MemExplainer attribution and literal selected-history evaluation."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import textwrap
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'agop_iterative_v1'
sys.path.insert(0, str(BASE))
from run import DEFAULT_PARENT, Replay, read, save, sha
sys.path.insert(0, str(DEFAULT_PARENT))
import features as f
import native
from utils.linkdata_processing import get_data_node_classification
from utils.utils import get_neighbor_finder, RandEdgeSampler


def load_data():
    before = Path.cwd()
    try:
        os.chdir(f.PARENT)
        return get_data_node_classification('wikipedia', use_validation=False)
    finally:
        os.chdir(before)


def make_host(train, full):
    host = native.Host(f.PARENT / 'frozen_model.pth', stop=10000)
    host.finder = get_neighbor_finder(train, uniform=False, max_node_idx=max(full.unique_nodes))
    host.model.set_neighbor_finder(host.finder)
    return host


def source_parts(output):
    script = f.SOURCE / 'explain_link_prediction.py'
    source = script.read_text()
    names = {'kl_divergence', 'binary_prob_vector', 'binary_logits_vector', 'set_tgn_explain_dtype'}
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in names]
    env = dict(np=np, torch=torch)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), 'exec'), env)
    start = source.index('                edge_mask = np.zeros')
    end = source.index('\n    save_result_dict', start)
    body = textwrap.dedent(source[start:end])
    path = output / 'original_evaluation_body.py.txt'
    if path.exists():
        assert path.read_text() == body
    else:
        path.write_text(body)
    return env, compile(body, str(path), 'exec')


def official_evaluate(host, train, case, kept, original, output):
    env, code = source_parts(output)
    host.reset()
    event = case['event']
    results = {event: {'original_pos_prob': original,
                       'original_prob': env['binary_prob_vector'](original)}}
    env.update(tgn=host.model, train_data=train, select_edge_list=list(kept), target_idx=event,
               args=SimpleNamespace(use_memory=True, bs=100, n_degree=10, verbose_debug=False),
               total_batch=100, num_instance=len(train.sources), explain_number_edges=20,
               EXPLAIN_DTYPE=torch.float64, device=torch.device('cpu'),
               train_rand_sampler=RandEdgeSampler(train.sources, train.destinations, seed=0),
               total_select_edge_dict=results, selection_key='given_3')
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        exec(code, env)
    result = results[event]
    return dict(probability_error=float(result['given_3_positive_prob_abs_diff']),
                probability=float(result['given_3_selected_edges_prob'][0]),
                kl=float(result['given_3_kl_original_to_selected_edges']))


class NativeReplay(Replay):
    def state(self, mask):
        if mask not in self.states:
            selected = [e for i, e in enumerate(self.case['events']) if mask & (1 << i)]
            # The original script's target batch does not update its own input memory.
            historical = [e for e in selected if e <= self.case['stop']]
            with torch.no_grad():
                memory = self.host.replay_selected(historical, native=True)
                state = f.capture(self.host, self.case, memory,
                                  [self.case['source'], self.case['destination']])
            state['root_indices'] = torch.tensor([0, 1], dtype=torch.long)
            self.states[mask] = state
        return self.states[mask]

    def finish(self):
        masks = sorted(self.states)
        np.savez_compressed(self.output / 'replayed_features.npz',
                            masks=np.array([str(m) for m in masks]),
                            X=np.stack([self.feature(m) for m in masks]),
                            logits=[float(self.states[m]['logit'][0]) for m in masks])
        return dict(unique_native_replays=len(masks), gradient_evaluations=self.gradients,
                    max_native_cut_error=max(self.parity, default=0.),
                    finite_differences=self.derivatives, seconds=time.perf_counter() - self.started)


def prepare(output):
    full, _, _, train, _, _ = load_data()
    host = make_host(train, full)
    assert np.array_equal(train.edge_idxs[:10020], np.arange(1, 10021))
    cases = [dict(id=str(int(train.edge_idxs[i])), event=int(train.edge_idxs[i]),
                  source=int(train.sources[i]), destination=int(train.destinations[i]),
                  timestamp=float(train.timestamps[i]), stop=10000)
             for i in range(10000, 10020)]
    save(output / 'CASES.json', cases)
    dictionaries = ({}, {}, {})
    dirty = None
    checks = []
    began = time.perf_counter()
    with torch.no_grad():
        for start in range(0, 10000, 100):
            batch = host.events.iloc[start:start + 100]
            if start == 100:
                old = host.model.memory.backup_memory()
                direct = ({}, {}, {})
                host.batch(batch, direct)
                expected = host.model.memory.backup_memory()
                host.model.memory.restore_memory(old)
                host.message_step(batch, dictionaries, record_nodes=dirty)
                actual = host.model.memory.backup_memory()
                for index in (0, 1):
                    assert torch.equal(expected[index], actual[index])
                active_expected = {n for n, messages in expected[2].items() if messages}
                active_actual = {n for n, messages in actual[2].items() if messages}
                assert active_expected == active_actual
                for node in active_expected:
                    assert len(expected[2][node]) == len(actual[2][node])
                    for a, b in zip(expected[2][node], actual[2][node]):
                        assert torch.equal(a[0], b[0]) and a[1:] == b[1:]
                attribution_error = 0.
                for node, times in direct[0].items():
                    for timestamp, record in times.items():
                        saved = dictionaries[0][node][timestamp]
                        for key, value in record.items():
                            if torch.is_tensor(value):
                                attribution_error = max(attribution_error, float((value - saved[key]).abs().max()))
                            else:
                                assert value == saved[key]
                assert attribution_error < 1e-8
                checks.append(dict(batch=1, memory_equal=True, messages_equal=True,
                                   attribution_max_error=attribution_error))
                del old, direct, expected, actual
            else:
                host.message_step(batch, dictionaries, record_nodes=dirty)
            dirty = set(map(int, np.r_[batch.u.to_numpy(), batch.i.to_numpy()]))
            if (start + 100) % 1000 == 0:
                print(json.dumps(dict(stage='native_warmup', events=start + 100,
                                      seconds=time.perf_counter() - began)), flush=True)
        before_targets = host.model.memory.backup_memory()
        # Same native target-batch call as the original script, including updates.
        outputs = host.batch(host.events.iloc[10000:10020], dictionaries)
        for index, case in enumerate(cases):
            host.model.memory.restore_memory(before_targets)
            z, contributions, audit = native.native_attribute(host, case, dictionaries, outputs, cases, index)
            assert abs(audit['decoder_forward_error']) < 1e-8
            assert np.isfinite(list(contributions.values())).all()
            events = sorted(contributions)
            assert all(0 < e and host.events.iloc[e - 1].ts < case['timestamp'] for e in events)
            case['events'] = events
            case['keep'] = min(3, len(events))
            assert case['keep'] > 0
            save(output / 'native' / f"{case['id']}.json",
                 dict(case=case, logit=z, contributions=contributions, audit=audit))
            print(json.dumps(dict(stage='native_attribution', case=case['id'], candidates=len(events))), flush=True)
    save(output / 'CASES.json', cases)
    save(output / 'PREPARE.json', dict(seconds=time.perf_counter() - began, warmup_checks=checks,
                                      original_config=str(f.SOURCE / 'configs/explain_link_prediction_wikipedia.json'),
                                      trace_start=0, full_train_neighbor_lookup=True))
