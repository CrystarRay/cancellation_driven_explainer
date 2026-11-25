"""Independent forward bitset and selected-donor route audit from the original event stream."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'long_range_feature_attribution_h0' / 'source'))
from independent_path import Dataset, retrieval, selected


def active_bits(bits):
    # Linear traversal of contiguous bytes even in a graph with >100,000 historical events.
    if not bits:
        return set()
    payload = bits.to_bytes((bits.bit_length() + 7) // 8, 'little')
    return set(np.flatnonzero(np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder='little')).tolist())


def read_queries():
    return pd.read_csv(ROOT / 'tables/queries.csv')


def forward_populations(data, queries):
    raw = pd.concat([data.train, data.val, data.test])
    finder = data.finder(raw)
    groups = data.train_batches + data.val_batches + data.batches(data.test)
    state = {}
    previous = 0
    for q in queries.sort_values('batch').to_dict('records'):
        for group in groups[previous:int(q['batch'])]:
            update = {u: state.get(u, 0) | state.get(v, 0) | (1 << ev)
                      for u, (v, ev) in selected(group).items()}
            state.update(update)
        previous = int(q['batch'])
        nodes, slots = retrieval(finder, q)
        memory = 0
        for node in nodes:
            memory |= state.get(node, 0)
        reached = active_bits(memory)
        direct = set(slots)
        yield q, nodes, slots, reached, direct


def verify_donors(group_data, q, nodes, slots, frame):
    ends = {q['source'], q['destination']}
    reports = []
    for record in frame.to_dict('records'):
        donor = int(record['event'])
        state = {}
        for group in group_data[int(record['event_batch']):int(q['batch'])]:
            nxt = {}
            for receiver, (partner, event) in group.items():
                a, b = state.get(receiver), state.get(partner)
                if a is None and b is None and event != donor:
                    continue
                paths = [i for i in (a, b) if i is not None]
                if event == donor:
                    paths.append((0, 0, 1))
                nxt[receiver] = (1 + min(p[0] for p in paths), 1 + max(p[1] for p in paths), sum(p[2] for p in paths))
            state.update(nxt)
        terms = [(state[u][0], state[u][1], copies*state[u][2], u)
                 for u, copies in nodes.items() if u in state]
        if slots[donor]:
            terms.append((0, 0, slots[donor], None))
        assert terms
        lo, hi, path_count = min(t[0] for t in terms), max(t[1] for t in terms), sum(t[2] for t in terms)
        assert (lo, hi, path_count) == (int(record['min_depth']), int(record['max_depth']), int(record['path_count'])), (q, donor)
        reports.append(dict(query=q['query'], event=donor, min_depth=lo, max_depth=hi,
                            paths=str(path_count), direct_slots=slots[donor],
                            endpoint_paths=str(sum(n for _, _, n, u in terms if u in ends))))
    return reports


def run():
    start = perf_counter()
    data = Dataset()
    queries = read_queries()
    donor_file = ROOT / 'tables/donors.csv'
    donors = pd.read_csv(donor_file, dtype={'path_count': str})
    groups = [selected(g) for g in data.train_batches + data.val_batches + data.batches(data.test)]
    populations, checked = [], []
    for q, nodes, slots, reached, direct in forward_populations(data, queries):
        query = int(q['query'])
        all_events = pd.read_csv(ROOT / 'tables' / f'events_{query}.csv.gz', dtype={'path_count': str})
        expected = set(all_events.event.astype(int))
        union = reached | direct
        assert expected == union, (query, len(expected-union), len(union-expected))
        expected_direct = set(all_events.loc[all_events.direct_slots > 0, 'event'].astype(int))
        assert direct == expected_direct
        expected_memory = set(all_events.loc[all_events.max_depth > 0, 'event'].astype(int))
        assert expected_memory == reached
        checked += verify_donors(groups, q, nodes, slots, donors[donors['query'] == query].merge(
            all_events, on='event', suffixes=('_manifest',''), how='left'))
        populations.append(dict(query=query, structural_union=len(union), memory_only=len(reached-direct),
                                direct_only=len(direct-reached), mixed=len(direct & reached), shared_appearance_count=sum(slots.values())-len(slots),
                                original_addresses=172*len(union),
                                sorted_event_hash=hashlib.sha256(np.asarray(sorted(union),dtype='<u8').tobytes()).hexdigest()))
    pd.DataFrame(populations).to_csv(ROOT/'audit/populations_reproduced.csv', index=False)
    pd.DataFrame(checked).to_csv(ROOT/'audit/donor_depth_reproduced.csv', index=False)
    print(json.dumps(dict(queries=len(queries), checked_donors=len(checked), elapsed=perf_counter()-start)))


if __name__ == '__main__':
    run()
