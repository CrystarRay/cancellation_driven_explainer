"""Independent recomputation from sealed attributions and native outputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def magnitude_order(values):
    return sorted(range(len(values)), key=lambda j: (-abs(values[j]), j))


def rho(a, b):
    x, y = rankdata(a), rankdata(b)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def result(split):
    barrier = ROOT / 'locks' / f'{split}_selections.json'
    files = json.loads(barrier.read_text())
    if split == 'test':
        release = json.loads((ROOT / 'locks/release.json').read_text())
        for name, checksum in release['hashes'].items():
            assert digest(ROOT / name) == checksum, name
    details = []
    depth = []
    for name, checksum in files.items():
        path = ROOT / name
        assert digest(path) == checksum
        seal = json.loads(path.read_text())
        p = path.parent
        assert digest(p / 'scores.npz') == seal['scores']
        assert digest(p / 'rankings.json') == seal['rankings']
        ranks = json.loads((p / 'rankings.json').read_text())
        actuals = np.load(p / 'effects.npz')
        y, f = actuals['singleton'], float(actuals['original'])
        mat = abs(y) >= max(1e-7, .01 * max(abs(y)))
        order = magnitude_order(y)
        groups = {tuple(np.flatnonzero(mask)): tuple(logits)
                  for mask, logits in zip(actuals['group_mask'], actuals['group_logits'])}
        metrics = pd.read_csv(p / 'metrics.csv').set_index('method')
        sparse = pd.read_csv(p / 'sparse.csv').set_index(['method', 'k'])
        scores = np.load(p / 'scores.npz')
        max_acc = max_group = 0.
        for method, idx in ranks.items():
            a = scores[method]
            assert len(set(idx)) == len(y) and idx == magnitude_order(a)
            err = abs(y - a)
            target = np.array([np.mean(err), np.sum(err)/max(1e-12, np.sum(abs(y))),
                               rho(a, y), rho(abs(a), abs(y)), len(set(order[:16]).intersection(idx[:16]))/16,
                               np.mean(np.sign(a[mat]) == np.sign(y[mat])) if mat.any() else np.nan])
            saved = metrics.loc[method, ['mae','relative_mae','signed_rho','magnitude_rho','overlap','sign_agree']].to_numpy(float)
            assert np.allclose(target, saved, rtol=1e-12, atol=1e-13, equal_nan=True)
            max_acc = max(max_acc, np.nanmax(abs(target - saved)))
            for k in (4,8,16,32):
                drop, keep = groups[tuple(sorted(idx[:k]))]
                delta = f - drop
                response = a[idx[:k]].sum()
                target_sparse = [abs(delta), abs(f - keep), delta, response]
                observed = sparse.loc[(method,k), ['comp','suff','signed_drop','signed_pred']].to_numpy(float)
                assert np.allclose(target_sparse, observed, rtol=1e-12, atol=1e-13)
                max_group = max(max_group, np.max(abs(target_sparse - observed)))
            depth.append(dict(method=method,query=seal['query'],seed=seal['seed'],category=seal['category'],nmae=target[1]))
        details.append(dict(seed=seal['seed'], query=seal['query'], category=seal['category'],
                            rankings=len(ranks), rows=len(sparse), max_accuracy_diff=max_acc, max_sparse_diff=max_group))
    # Re-form long-minus-short effects within target, keeping its three seeds together.
    depth = pd.DataFrame(depth)
    original_ci = pd.read_csv(ROOT/'tables'/f'{split}_paired_depth.csv')
    original_ci = original_ci.query("metric=='relative_mae' and new=='long' and old=='short'").set_index('method')
    rows=[]
    for method,group in depth.groupby('method'):
        by_q = group.groupby(['query','category']).nmae.mean().unstack()
        values = (by_q.long - by_q.short).to_numpy()
        sampled = np.random.default_rng(190221).choice(values,(5000,len(values)),replace=True)
        lo, hi = np.quantile(np.mean(sampled,axis=1),[.025,.975])
        repro = [values.mean(), lo, hi]
        assert np.allclose(original_ci.loc[method,['diff','lower','upper']].to_numpy(float), repro)
        rows.append(dict(method=method,long_minus_short=repro[0],lower=lo,upper=hi,n_targets=len(values)))
    pd.DataFrame(rows).to_csv(ROOT/'audit'/f'paired_{split}_reproduced.csv',index=False)
    pd.DataFrame(details).to_csv(ROOT/'audit'/f'metrics_{split}_reproduced.csv',index=False)


if __name__ == '__main__':
    for split in ('dev','test'):
        result(split)
