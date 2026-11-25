"""Audit author solver against exact games and quantify the effect of doubling its inner budget."""
from argparse import ArgumentParser
from math import comb
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from harness import Calls, F3, ROOT, load_fn, rank, roster
from published import score

class TableOracle:
    """Reuses all 256 independently evaluated native intervention labels."""
    def __init__(self, x, ref, ids, logits):
        self.fn = SimpleNamespace(events=(739, 151))
        self.x, self.ref, self.ids, self.logits = x, ref, ids, logits

    def val(self, xs):
        xs = np.atleast_2d(xs)
        included = (xs[:, self.ids] == self.x[self.ids])
        copies = np.tile(self.ref, (len(xs), 1))
        copies[:,self.ids] = np.where(included, self.x[self.ids], self.ref[self.ids])
        np.testing.assert_array_equal(xs, copies)
        return self.logits[included @ (1 << np.arange(len(self.ids)))]

def exact_flat(table):
    n = int(np.log2(len(table)))
    answer = np.zeros(n)
    for s in range(len(table)):
        k = s.bit_count()
        for j in range(n):
            if not s & (1 << j):
                answer[j] += (table[s | 1 << j] - table[s]) / (n * comb(n - 1, k))
    np.testing.assert_allclose(answer.sum(), table[-1] - table[0], atol=1e-10)
    return answer

def restricted_games():
    rows = []
    for seed in (11,29,47):
        for path in sorted((F3 / 'subgames/dev' / f'seed{seed}').glob('q*.npz')):
            q = int(path.stem[1:])
            archive = np.load(path)
            ids,table = archive['ids'],archive['coalition_logits']
            data = np.load(F3 / f'runs/dev/seed{seed}/{q}/base/L2/scores.npz')
            x, base = data['x'],data['reference']
            ref = x.copy()
            ref[ids] = base[ids]
            op = TableOracle(x,ref,ids,table)
            est, costs, _ = score(op,x,ref,q)
            target = {'temporal_owen': archive['exact'], 'kernelshap': exact_flat(table)}
            for name, a in est.items():
                assert (np.delete(a, ids) == 0).all()
                diffs = a[ids] - target[name]
                if name == 'kernelshap':
                    np.testing.assert_allclose(diffs,0,atol=1e-10)
                rows.append(dict(seed=seed,query=q,method=name,mae=np.abs(diffs).mean(),maxerr=np.abs(diffs).max(),efficiency_gap=a.sum()-(table[-1]-table[0]),rows=costs[name][1],spearman=spearmanr(a[ids],target[name]).statistic))
    assert len(rows) == 24
    pd.DataFrame(rows).to_csv(ROOT/'tables/restricted_development_solver_accuracy.csv',index=False)

def doubled(seed):
    rows = []
    for q in roster('dev')['query'].iloc[:2]:
        folder = ROOT / f'runs/dev/seed{seed}/{q}'
        one = np.load(folder/'scores.npz')
        x, ref = one['x'],one['ref']
        op = Calls(load_fn('dev',seed,q))
        two, costs, _ = score(op,x,ref,q,budget_multiplier=2)
        np.savez_compressed(folder/'published_2x.npz',**two)
        for name, b in two.items():
            a = one['original_'+name]
            measure = np.abs(a-b)
            for k in (4,8,16,32):
                first, second = set(rank(a)[:k]),set(rank(b)[:k])
                rows.append(dict(seed=seed,query=q,method=name,k=k,seconds_2x=costs[name][0],rows_2x=costs[name][1],mae=measure.mean(),relative_l2=np.linalg.norm(a-b)/max(1e-15,np.linalg.norm(b)),spearman=spearmanr(a,b).statistic,topk_jaccard=len(first&second)/len(first|second)))
    pd.DataFrame(rows).to_csv(ROOT/f'tables/doubled_solver_budget_seed{seed}.csv',index=False)

if __name__=='__main__':
    args = ArgumentParser()
    args.add_argument('mode',choices=['restricted','doubled'])
    args.add_argument('--seed',type=int,default=11)
    a=args.parse_args()
    if a.mode=='restricted':
        restricted_games()
    else:
        doubled(a.seed)
