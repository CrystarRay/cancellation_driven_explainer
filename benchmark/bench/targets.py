"""Native target lists, native hop files, and a seeded replica of the native
target generator used only for disjoint development pools."""
import contextlib
import csv
import io
import itertools
import os

import numpy as np

from . import host, paths

LIST_NAMES = {"cf_existed": "existed_cf", "cf_nonexisted": "nonexisted_cf",
              "fac_existed": "existed_fac", "fac_nonexisted": "nonexisted_fac"}
HOP_DATA = {"wikipedia": "wiki", "reddit": "redi"}


def native_list(dataset, backbone, kind):
    f = paths.NATIVE / f"dataset/test_data/test_{LIST_NAMES[kind]}_{backbone}_{dataset}.csv"
    return np.loadtxt(f, delimiter=","), f


def native_hops(dataset, backbone, kind, row):
    """Exactly the native get_hops lookup (substring match of the row index)."""
    folder = paths.NATIVE / f"dataset/hops/{kind}/{backbone}_{HOP_DATA[dataset]}"
    index = f"{row:02d}"
    for name in os.listdir(folder):
        if index in name:
            with open(folder / name) as f:
                return [[int(float(x)) for x in r] for r in csv.reader(f)], name
    raise FileNotFoundError((folder, index))


def compute_hops(events_target, target, num_neighbors=10, finder=None):
    """Replica of one_2hop.get_hop_run's hop table (1-hop event + its 2-hop events).

    one_2hop builds a finder from the (possibly overwritten) target events. The
    finder uses strict ts < cut_time, so an overwritten row at the target time
    never enters any hop query; the model finder is therefore equivalent. The
    plan builder still checks equality with every native hop file.
    """
    host.bootstrap()
    if finder is None:
        from dataset.utils_dataset import construct_tgat_neighbor_finder
        finder = construct_tgat_neighbor_finder(events_target)
    nodes = [int(target[0]), int(target[1])]
    ts = [float(target[2])] * 2
    n1, e1, t1 = finder.get_temporal_neighbor(nodes, ts, num_neighbors=num_neighbors)
    e1, t1, n1 = e1.flatten(), t1.flatten(), n1.flatten()
    one_e = [e for e in e1 if e != 0]
    one_t = [t for t in t1 if t != 0]
    one_n = [n for n in n1 if n != 0]
    assert len(one_n) == len(one_e) == len(one_t)
    _, e2, _ = finder.get_temporal_neighbor(one_n, one_t, num_neighbors=num_neighbors,
                                            edge_idx_preserve_list=events_target.index)
    table = []
    for i in range(len(one_e)):
        table.append([int(one_e[i])] + [int(x) for x in e2[i]])
    flat = np.array(list(itertools.chain(one_e, e2.flatten())))
    unique = np.unique(flat[flat != 0]).tolist()
    return table, unique


def generate_pool(model, cfg, events, base_explainer, existed, n, seed, exclude):
    """Seeded replica of native create_targets.py sampling (index>=10000,
    random event for existing; independently drawn src/dst/time for
    non-existing; keep only targets the model predicts correctly and with a
    non-empty candidate set). Used only for development pools."""
    rng = np.random.RandomState(seed)
    pool, seen = [], set(exclude)
    eligible = events[events.index >= 10000]
    attempts = 0
    while len(pool) < n:
        attempts += 1
        assert attempts < 100000
        s = int(rng.randint(2 ** 31 - 4))
        idx = eligible.sample(n=1, random_state=s).index[0]
        if existed:
            src, dst, t = events.iloc[idx - 1, 0], events.iloc[idx - 1, 1], events.iloc[idx - 1, 2]
        else:
            i1 = eligible.sample(n=1, random_state=s + 1).index[0]
            src = events.iloc[i1 - 1, 0]
            i2 = eligible.sample(n=1, random_state=s + 2).index[0]
            dst = events.iloc[i2 - 1, 1]
            idx = eligible.sample(n=1, random_state=s + 3).index[0]
            t = events.iloc[idx - 1, 2]
        target = [float(src), float(dst), float(t), float(idx)]
        key = (int(src), int(dst), float(t), int(idx))
        if key in seen:
            continue
        ev, cands = host.candidates_for(model, cfg, events, base_explainer, target, existed)
        if not cands:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            p = float(model.get_prob(*host.inputs(target), edge_idx_preserve_list=ev)[0])
        if (existed and p > 0.5) or (not existed and p < 0.5):
            pool.append(target)
            seen.add(key)
    return pool
