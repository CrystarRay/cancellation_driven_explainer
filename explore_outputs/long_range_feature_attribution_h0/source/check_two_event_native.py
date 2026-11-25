"""Supplementary simultaneous two-row parity check on the six locked held-out games."""
import json

import numpy as np
import pandas as pd
import torch

from independent_native import commit, score
from independent_path import ROOT, Dataset, empty, model, replay_step, parameter_hash
from native_h0 import load_context


@torch.no_grad()
def check():
    games = [game for game in json.loads((ROOT/'locks/release.json').read_text())['games'] if game[1] == 'two']
    roster = pd.read_csv(ROOT/'cohort.csv').set_index(['query', 'event'])
    data = Dataset()
    groups = data.train_batches + data.val_batches + data.batches(data.test)
    finder = data.finder(pd.concat([data.train, data.val, data.test]))
    rows = []
    for seed in (11, 29, 47):
        net, ck = model(data, seed, 1985, 'cpu')
        net.set_neighbor_finder(finder)
        memory, last = empty(net)
        previous = 0
        for query, _, events in games:
            record = roster.loc[(query, events[0])].to_dict()
            start = min(roster.loc[(query, event), 'event_batch'] for event in events)
            for group in groups[previous:start]:
                memory, last = replay_step(net, memory, last, group)
            previous = start
            fn = load_context(seed, query, tuple(events))
            event_ids = torch.tensor(events, dtype=torch.long)
            factual = net.edge_raw_features[event_ids].clone()
            x, ref = fn.x.reshape(2,-1), fn.ref.reshape(2,-1)
            assert torch.equal(x, factual)
            probes = (('observed', x), ('reference', ref), ('midpoint', (x+ref)/2),
                      ('direct_observed', torch.stack((x[0],ref[1]))),
                      ('long_observed', torch.stack((ref[0],x[1]))))
            for name, probe in probes:
                net.memory.memory.copy_(memory)
                net.memory.last_update.copy_(last)
                try:
                    net.edge_raw_features[event_ids] = probe
                    for group in groups[start:int(record['batch'])]:
                        commit(net, group)
                    native = score(net, net.memory.memory, record)
                finally:
                    net.edge_raw_features[event_ids] = factual
                compact = float(fn(probe.reshape(1,-1))[0])
                rows.append(dict(seed=seed, query=query, direct_event=events[0], long_event=events[1],
                                 probe=name, native=native, compact=compact, error=abs(native-compact)))
        assert ck['parameter_hash'] == parameter_hash(net)
    result = pd.DataFrame(rows)
    result.to_csv(ROOT/'audit/two_event_native.csv', index=False)
    assert len(result) == 30 and np.all(result.error < 1e-8)
    print(f'{len(result)} two-event forward checks, maximum logit discrepancy {result.error.max():.4g}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    check()
