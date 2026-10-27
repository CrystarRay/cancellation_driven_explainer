"""Neutral helpers shared by every packet-based explainer in this repository.

Imports only numpy. Nothing here is specific to QIEA-TGX(+) or to any other explainer:
- NativeEval: counted, de-duplicated native forwards of the explained model under a hard budget;
- unique_rows: de-duplicate boolean set matrices;
- hop_structure / canon: the candidate set's 1-hop / 2-hop structure and the hop-canonical form (a 2-hop event
  whose every connecting 1-hop event is absent from the evaluated graph is an exact no-op of the model's
  recent-K neighbour sampling, so its flip is cleared).
"""
import numpy as np


class Budget(Exception):
    pass


class NativeEval:
    """Counted native forwards with de-duplication. forward(kept_event_ids) -> logit (float)."""

    def __init__(self, forward, candidates, mode, budget):
        self.forward_fn, self.mode, self.budget = forward, mode, budget
        self.cands = np.asarray(candidates, dtype=np.int64)
        self.cache, self.order, self.calls = {}, [], 0

    def kept(self, x):
        return sorted(map(int, self.cands[~x] if self.mode == "delete" else self.cands[x]))

    def _forward(self, kept):
        if self.calls >= self.budget:
            raise Budget
        self.calls += 1
        return float(self.forward_fn(kept))

    def full(self):
        return self._forward(sorted(map(int, self.cands)))

    def __call__(self, x):
        key = x.tobytes()
        if key not in self.cache:
            self.cache[key] = self._forward(self.kept(x))
            self.order.append(x.copy())
        return self.cache[key]

    def seen(self, x):
        return x.tobytes() in self.cache


def unique_rows(M):
    if len(M) == 0:
        return M
    _, idx = np.unique(np.packbits(M, axis=1), axis=0, return_index=True)
    return M[np.sort(idx)]


def hop_structure(case, N):
    """1-hop / 2-hop positions and 2-hop->1-hop connectivity from the candidate set's hop table."""
    pos = {int(e): i for i, e in enumerate(case["candidates"])}
    one = []
    for row in case["hops"]:
        if int(row[0]) in pos and pos[int(row[0])] not in one:
            one.append(pos[int(row[0])])
    one = np.array(one, dtype=np.int64)
    two = np.array([i for i in range(N) if i not in set(one.tolist())], dtype=np.int64)
    A = np.zeros((len(two), len(one)), bool)
    tpos = {int(t): j for j, t in enumerate(two)}
    for row in case["hops"]:
        if int(row[0]) not in pos:
            continue
        j1 = int(np.flatnonzero(one == pos[int(row[0])])[0])
        for e in row[1:]:
            if int(e) in pos and pos[int(e)] in tpos:
                A[tpos[pos[int(e)]], j1] = True
    return one, two, A


def canon(M, hop, mode):
    """Hop-canonical form of the set matrix M (keep mode: flips = kept events; delete mode: deleted events)."""
    if hop is None or len(M) == 0:
        return M
    one, two, A = hop
    if not len(two) or not len(one):
        return M
    present1 = M[:, one] if mode == "keep" else ~M[:, one]
    ok = (present1.astype(np.float32) @ A.T.astype(np.float32)) > 0.5  # [B, |two|]; exact small counts (BLAS)
    M = M.copy()
    M[:, two] &= ok
    return M
