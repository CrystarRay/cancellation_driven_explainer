"""CancellationExplainer: a standalone cancellation-driven explainer for temporal GNNs (TGAT / TGN).

Every native evaluation, every move and the search distribution are decided by the signed per-route packet
decomposition of the explained model (bench/packets.py: per-context, per-head attention-output deltas, with the TGN
complement expansion and the TGAT Mobius completion) and an online ridge correction fitted on native forwards.

Search (our own design; no QIEA-TGX(+) or other explainer component):
- A: packet-scored beam pool over single additions and synergy/group blocks; the best pool sets are evaluated natively;
- B: scorer-pruned native greedy;
- H: 1-hop layer screen (all 1-hop-only sets of the largest sizes when they are few), best few evaluated natively;
- E: packet-screened cross-entropy search over event subsets (Gumbel-top-k draws, packet Banzhaf + cancellation prior,
     elite updates, Jaccard-diverse native batches);
- L: packet local search to convergence (no native forward per step) from the best Jaccard-diverse native sets;
- C: local search (add / remove / swap / synergy-block moves, at-cap block-swaps and 2-step ejections, and
     packet-guided ruin-and-recreate candidates).
Also: hop-canonical sets (a 2-hop event is a no-op while none of its 1-hop connectors is present), the empty factual
candidate, and a hard budget of native forwards.

Imports: numpy, torch, bench.packets (the scorer) and bench.common (neutral helpers). The explained model and the
case data are passed in by the caller.
"""
import time

import numpy as np
import torch

from .. import packets
from ..common import Budget, NativeEval, canon, hop_structure, unique_rows as _unique

TYPES = {"cf_existed": (0, 1), "cf_nonexisted": (0, 0), "fac_existed": (1, 1), "fac_nonexisted": (1, 0)}

DEFAULTS = {
    'scorer': 'packets',
    'order': 2,
    'tgn_order': 2,
    'bidir': 0,
    'canon': 0,
    'fast_tgn': 0,
    'tgn_pairs': 0,
    'tgn_bidir': 0,
    'mobius': 0,
    'exact': 0,
    'allow_empty': 0,
    'h_enum_max': 30000,
    'h_evals': 8,
    'h_jaccard': 0.7,
    'e_evals': 400,
    'e_draws': 2048,
    'e_batch': 8,
    'e_jaccard': 0.7,
    'e_seed_frac': 0.25,
    'e_elite': 0.1,
    'e_screen_elite': 32,
    'e_smooth': 0.3,
    'e_clip': 0.02,
    'e_prior_samples': 128,
    'e_mask': 0.5,
    'e_cap_mass': 0.6,
    'e_enum_max': 150000,
    'density_feats': 0,
    'budget': 500,
    'beam_width': 32,
    'pair_blocks': 64,
    'group_blocks': 1,
    'initial_evals': 20,
    'greedy_m': 6,
    'local_m': 10,
    'incumbents': 3,
    'ridge': 2.0,
    'chunk': 2048,
    'device': 'cuda',
    'native_device': 'cuda',
    'gpu_mem_fraction': 0.35,
    'phases': 'ABC',
    'c_diverse': 0.0,
    'c_sweep': 0,
    'c_capswap': 0,
    'c_eject_top': 10,
    'c_eject_adds': 20,
    'c_lns': 0,
    'l_starts': 3,
    'l_steps': 30,
    'l_jaccard': 0.7,
    'l_capswap': 0,
    'c_lns_temp': 1.0,
}


class CancellationExplainer:
    """explainer = CancellationExplainer(model, backbone, kind, phi, **params); record = explainer.explain(case, forward)."""

    def __init__(self, model, backbone, kind, phi, name="cancellation_explainer", **params):
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown parameters: {sorted(unknown)}")
        self.name, self.kind, self.phi = name, kind, float(phi)
        self.p = dict(DEFAULTS, **params)
        if not torch.cuda.is_available():
            self.p["device"] = self.p["native_device"] = "cpu"
        self.model, self.backbone = model, backbone
        self.hop = None
        self.dctx = None
        self.factual, self.existed = TYPES[kind]
        self.mode = "keep" if self.factual else "delete"
        self.sign = 1.0 if self.factual == self.existed else -1.0

    def _canon(self, M):
        """Hop-canonical form (bench.common.canon)."""
        if not self.p["canon"]:
            return M
        return canon(M, self.hop, self.mode)

    def _hop_structure(self, case, N):
        return hop_structure(case, N)

    def _g(self, M):
        """Uncorrected predicted objective (sign*logit) for bool matrix M [B,N] (cached)."""
        if len(M) == 0:
            return np.zeros(0)
        if self.p["scorer"] in ("additive", "additive_ctx"):
            self.eng.surrogate_calls += len(M)
            return self.obj0 + M.astype(np.float64) @ self.single_gain
        keys = [m.tobytes() for m in M]
        out = np.array([self._gcache.get(k, np.nan) for k in keys])
        miss = np.flatnonzero(np.isnan(out))
        ch = self.p["chunk"]
        for i in range(0, len(miss), ch):
            idx = miss[i:i + ch]
            v = self.sign * self.eng.predict(torch.as_tensor(M[idx])).double().cpu().numpy()
            out[idx] = v
            if len(self._gcache) > 600000:      # bound memory; values are recomputable
                self._gcache.clear()
            for j, val in zip(idx, v):
                self._gcache[keys[j]] = val
        return out

    def _feats(self, M):
        """Ridge design: event indicators (+ keep-mode per-context excess e_c = max(n_c - 2, 0)
        and e_c^2, n_c = kept own events of lower context c; order-2 packets are exact for n_c <= 2)."""
        X = M.astype(np.float64)
        if self.dctx is None:
            return X
        Mp = np.concatenate([M, np.zeros((len(M), 1), bool)], 1)
        n = Mp[:, self.dctx].sum(-1).astype(np.float64)          # [B, C_dense]
        e = np.maximum(n - 2.0, 0.0)
        return np.concatenate([X, e, e * e], 1)

    def _corr(self, M):
        return np.zeros(len(M)) if self.w is None else self.b + self._feats(M) @ self.w

    def _ghat(self, M):
        return self._g(M) + self._corr(M)

    def _refit(self):
        xs = [x for x in self.native.order if x.any()]
        if len(xs) < 5:
            self.w, self.b = None, 0.0
            return
        X = self._feats(np.stack(xs))
        y = np.array([self.sign * self.native.cache[x.tobytes()] for x in xs])
        r = y - self._g(np.stack(xs))
        mu = r.mean()
        self.w = np.linalg.solve(X.T @ X + self.p["ridge"] * np.eye(X.shape[1]), X.T @ (r - mu))
        self.b = mu

    def _nobj(self, x):
        return self.sign * self.native(x)

    def _moves(self, x, cap, swaps=True):
        """Vectorised neighbourhood of state x (bool [N])."""
        N = len(x)
        S, O = np.flatnonzero(x), np.flatnonzero(~x)
        parts = []
        if len(S) > 1:
            R = np.repeat(x[None], len(S), 0)
            R[np.arange(len(S)), S] = False
            parts.append(R)
        if len(S) < cap and len(O):
            A = np.repeat(x[None], len(O), 0)
            A[np.arange(len(O)), O] = True
            parts.append(A)
        if swaps and len(S) and len(O):
            a, b = np.repeat(S, len(O)), np.tile(O, len(S))
            W = np.repeat(x[None], len(a), 0)
            W[np.arange(len(a)), a] = False
            W[np.arange(len(a)), b] = True
            parts.append(W)
        Bk = self._block_moves(x, cap)
        if len(Bk):
            parts.append(Bk)
        if not parts:
            return np.zeros((0, N), bool)
        M = _unique(self._canon(np.concatenate(parts)))
        sz = M.sum(1)
        return M[(sz >= 1) & (sz <= cap)]

    def _capswap_moves(self, x, cap):
        """Moves for incumbents at (or one below) the cap, where add-only block moves cannot apply:
        block-swap = insert a synergy/group block and drop the members with the smallest scorer marginal
        g(x) - g(x - e); 2-step ejection = follow-up swaps (all removals x the top additions) of the top 1-swaps."""
        N = len(x)
        S, O = np.flatnonzero(x), np.flatnonzero(~x)
        if len(S) < max(cap - 1, 1) or not len(O):
            return np.zeros((0, N), bool)
        R = np.repeat(x[None], len(S), 0)
        R[np.arange(len(S)), S] = False
        marg = self._ghat(x[None])[0] - self._ghat(self._canon(R))         # value of each member
        out = []
        for b in (self.blocks if self.blocks is not None else []):
            k = int((b & ~x).sum())
            if k == 0:
                continue
            cand = [s for s in S[np.argsort(marg)] if not b[s]][:k]
            if len(cand) < k:
                continue
            y = x.copy()
            y[cand] = False
            y |= b
            out.append(y)
        # 1-swaps ranked by the scorer, then their best follow-up swaps
        a, o = np.repeat(S, len(O)), np.tile(O, len(S))
        W = np.repeat(x[None], len(a), 0)
        W[np.arange(len(a)), a] = False
        W[np.arange(len(a)), o] = True
        W = self._canon(W)
        sw = self._ghat(W)
        adds_rank = {}
        for oi, s in zip(o, sw):
            adds_rank[oi] = max(adds_rank.get(oi, -np.inf), s)
        adds = np.array(sorted(adds_rank, key=lambda e: -adds_rank[e])[: self.p["c_eject_adds"]])
        for i in np.argsort(-sw)[: self.p["c_eject_top"]]:
            y = W[i]
            S2 = np.flatnonzero(y)
            A2 = adds[~y[adds]]
            if not len(S2) or not len(A2):
                continue
            r, ad = np.repeat(S2, len(A2)), np.tile(A2, len(S2))
            Y = np.repeat(y[None], len(r), 0)
            Y[np.arange(len(r)), r] = False
            Y[np.arange(len(r)), ad] = True
            out.append(Y)
        if not out:
            return np.zeros((0, N), bool)
        M = np.concatenate([o_[None] if o_.ndim == 1 else o_ for o_ in out])
        M = _unique(self._canon(M))
        sz = M.sum(1)
        return M[(sz >= 1) & (sz <= cap) & np.any(M != x[None], axis=1)]

    def _lns_moves(self, x, cap, rng):
        """Ruin-and-recreate candidates around incumbent x (c_lns per call): drop r ~ U{ceil(0.15|x|), ceil(0.5|x|)}
        members, Gumbel-top-r on a low set-conditioned packet marginal g(x) - g(x - e), and refill to the cap,
        Gumbel-top on the set-conditioned packet gain g(x + e) - g(x) of the non-members (packet scorer + ridge).
        The marginals carry the cancellation inside x: a member whose routes are cancelled by other members has a
        small marginal and is dropped first; an outside event that un-cancels x has a large gain."""
        N = len(x)
        S, O = np.flatnonzero(x), np.flatnonzero(~x)
        L = self.p["c_lns"]
        if not len(S) or not len(O):
            return np.zeros((0, N), bool)
        key = x.tobytes()
        if key not in self._lns_cache:
            R = np.repeat(x[None], len(S), 0)
            R[np.arange(len(S)), S] = False
            A = np.repeat(x[None], len(O), 0)
            A[np.arange(len(O)), O] = True
            g0 = self._ghat(x[None])[0]
            z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
            self._lns_cache[key] = (z(self._ghat(self._canon(R)) - g0), z(self._ghat(self._canon(A)) - g0))
        lo, ga = self._lns_cache[key]
        s, t = len(S), self.p["c_lns_temp"]
        r = rng.integers(max(1, int(np.ceil(0.15 * s))), max(1, int(np.ceil(0.5 * s))) + 1, L)
        rank_d = np.argsort(np.argsort(-(lo[None] + t * rng.gumbel(size=(L, s))), 1), 1)
        k = np.minimum(cap - s + r, len(O))
        rank_a = np.argsort(np.argsort(-(ga[None] + t * rng.gumbel(size=(L, len(O)))), 1), 1)
        out = np.repeat(x[None], L, 0)
        out[:, S] &= ~(rank_d < r[:, None])
        out[:, O] |= rank_a < k[:, None]
        M = _unique(self._canon(out))
        sz = M.sum(1)
        return M[(sz >= 1) & (sz <= cap) & np.any(M != x[None], axis=1)]

    def _block_moves(self, x, cap):
        """x | block for every block that adds >=1 new event and fits the cap."""
        if self.blocks is None or not len(self.blocks):
            return np.zeros((0, len(x)), bool)
        M = self._canon(self.blocks | x[None])
        sz = M.sum(1)
        ok = (sz <= cap) & (sz > x.sum())
        return M[ok]

    def _make_blocks(self, N, cap):
        rows = []
        for a, b in self.pairs:
            r = np.zeros(N, bool); r[[a, b]] = True; rows.append(r)
        if self.p["group_blocks"]:
            eng = self.eng
            for r_ in range(min(2, eng.slot_event.shape[0])):
                slots = [(int(eng.slot_event[r_, s_]), int(eng.slot_ctx[r_, s_])) for s_ in range(eng.slot_event.shape[1])
                         if eng.slot_event[r_, s_] >= 0]
                if len(slots) >= 2:
                    r = np.zeros(N, bool); r[[e for e, _ in slots]] = True; rows.append(r)
                by_node = {}
                for e, c in slots:
                    by_node.setdefault(eng.ctx_own[c]["src"], []).append(e)
                for evs in by_node.values():
                    if len(evs) >= 2:
                        r = np.zeros(N, bool); r[evs] = True; rows.append(r)
            own = eng.own_idx.cpu().numpy()
            for c in range(own.shape[0]):
                evs = own[c][own[c] >= 0]
                if len(evs) >= 2:
                    r = np.zeros(N, bool); r[evs] = True; rows.append(r)
        rows = [r for r in rows if 2 <= r.sum() <= cap]
        return _unique(np.stack(rows)) if rows else np.zeros((0, N), bool)

    def _beam(self, N, cap):
        W = self.p["beam_width"]
        level = np.zeros((1, N), bool)
        pool_M, pool_s = [], []
        seen = set()
        while len(level):
            cand = []
            for x in level:
                S, O = np.flatnonzero(x), np.flatnonzero(~x)
                if len(S) < cap and len(O):
                    A = np.repeat(x[None], len(O), 0)
                    A[np.arange(len(O)), O] = True
                    cand.append(A)
                Bk = self._block_moves(x, cap)
                if len(Bk):
                    cand.append(Bk)
            if not cand:
                break
            C = _unique(self._canon(np.concatenate(cand)))
            C = C[C.sum(1) >= 1]
            keys = [c.tobytes() for c in C]
            new = np.array([k not in seen for k in keys])
            C = C[new]
            if not len(C):
                break
            seen.update(k for k, n_ in zip(keys, new) if n_)
            sc = self._g(C)
            pool_M.append(C); pool_s.append(sc)
            top = np.argsort(-sc)[:W]
            level = C[top][C[top].sum(1) < cap]
        if not pool_M:
            return np.zeros((0, N), bool), np.zeros(0)
        return np.concatenate(pool_M), np.concatenate(pool_s)

    def _eval_top(self, M, scores, m):
        """Natively evaluate up to m best-scored, not yet evaluated sets."""
        done = 0
        for i in np.argsort(-scores):
            if done >= m:
                break
            if not self.native.seen(M[i]):
                self._nobj(M[i])
                done += 1
        return done

    def _sample_sets(self, logits, cap, M, rng, sizes):
        """M subsets by Gumbel-top-k without replacement: row i keeps the sizes[i] events with the largest
        logits + Gumbel noise; then hop-canonical clean-up (no-op 2-hop flips cleared)."""
        N = len(logits)
        g = logits[None] + rng.gumbel(size=(M, N))
        idx = np.argsort(-g, axis=1)
        rank = np.empty_like(idx)                     # inverse permutation = the rank of every event in its row
        np.put_along_axis(rank, idx, np.broadcast_to(np.arange(N), idx.shape), axis=1)
        return self._canon(rank < np.asarray(sizes)[:, None])

    def _sizes(self, cap, M, rng):
        """Half of the draws at the cap, half uniform in 1..cap."""
        s = rng.integers(1, cap + 1, M)
        s[: M // 2] = cap
        return s

    def _banzhaf_uniform(self, cap, rng):
        """Packet Banzhaf value of flipping each event over OUR uniform contexts (random subsets of uniform size
        0..cap-1, hop-canonical): b_i = E_S[g(S + i) - g(S)]. Equals the single gain under the additive scorer."""
        N = len(self.single_gain)
        S = self._sample_sets(np.zeros(N), cap, self.p["e_prior_samples"], rng,
                              rng.integers(0, max(cap, 1), self.p["e_prior_samples"]))
        gS = self._g(S)
        b = np.zeros(N)
        rows_i, cols_i = np.nonzero(~S)
        if len(rows_i):
            T = S[rows_i].copy()
            T[np.arange(len(rows_i)), cols_i] = True
            T = self._canon(T)
            gain = self._g(T) - gS[rows_i]
            np.add.at(b, cols_i, gain)
            cnt = np.bincount(cols_i, minlength=N)
            b = np.where(cnt > 0, b / np.maximum(cnt, 1), 0.0)
        return b

    def _phase_e(self, case, N, cap, rng):
        """Packet-screened cross-entropy search over event subsets (standalone). Logits start from the packet
        Banzhaf value over our uniform contexts plus the cancellation (masking) index; each round draws e_draws
        exact-size sets (Gumbel-top-k; some seeded with packet-synergy blocks), natively evaluates the e_batch
        packet(+ridge)-best of them under a Jaccard diversity filter, and moves the logits and the size distribution
        toward the elite natively evaluated (and top screened) sets."""
        from math import comb
        from itertools import combinations
        p = self.p
        target = self.native.calls + p["e_evals"]
        sizes_all = np.arange(1, cap + 1)
        E = lambda: np.stack(self.native.order) if self.native.order else np.zeros((0, N), bool)

        def pick(X, sc, m):
            """Up to m rows of X by descending sc, skipping rows too close (Jaccard) to chosen or evaluated sets.
            The test against the evaluated sets is vectorised over blocks of 256 rows (exact integer counts from a
            float32 matmul); the selection is identical to testing row by row."""
            ev = E()
            evf, ev_n = ev.astype(np.float32), ev.sum(1)
            chosen = []
            order = np.argsort(-sc)
            for s0 in range(0, len(order), 256):
                blk = order[s0:s0 + 256]
                if len(ev):
                    inter = np.rint(X[blk].astype(np.float32) @ evf.T).astype(np.int64)
                    union = X[blk].sum(1)[:, None] + ev_n[None] - inter
                    close = np.any(inter >= p["e_jaccard"] * np.maximum(union, 1), axis=1)
                else:
                    close = np.zeros(len(blk), bool)
                for i, c in zip(blk, close):
                    x = X[i]
                    if c or self.native.seen(x):
                        continue
                    if chosen:
                        R = X[chosen]
                        inter, union = (R & x).sum(1), (R | x).sum(1)
                        if np.any(inter >= p["e_jaccard"] * np.maximum(union, 1)):
                            continue
                    chosen.append(i)
                    if len(chosen) >= m:
                        return chosen
            return chosen

        # small search spaces: enumerate every set of size 1..cap and screen them all with the packet surrogate
        if sum(comb(N, k) for k in range(1, cap + 1)) <= p["e_enum_max"]:
            rows = [np.isin(np.arange(N), c) for k in range(1, cap + 1) for c in combinations(range(N), k)]
            X = _unique(self._canon(np.stack(rows)))
            X = X[X.sum(1) >= 1]
            while self.native.calls < target and len(X):
                ch = pick(X, self._ghat(X), p["e_batch"])
                if not ch:
                    break
                for i in ch:
                    self._nobj(X[i])
                self._refit()
            return
        b = self._banzhaf_uniform(cap, rng)
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        theta = z(b)
        if self.p["scorer"] == "packets" and p["e_mask"] > 0:
            _, cancel, _ = self._routes(N)
            theta = theta + p["e_mask"] * z(cancel)
        q = np.full(cap, 1.0 / cap)
        if self.mode == "delete" and cap > 1:
            q = np.full(cap, (1 - p["e_cap_mass"]) / (cap - 1))
            q[-1] = p["e_cap_mass"]
        blocks = self.blocks if self.blocks is not None else np.zeros((0, N), bool)
        stale = 0
        while self.native.calls < target and stale < 5:
            M = p["e_draws"]
            sizes = rng.choice(sizes_all, size=M, p=q / q.sum())
            X = self._sample_sets(theta, cap, M, rng, sizes)
            ns = int(round(p["e_seed_frac"] * M)) if len(blocks) else 0
            if ns:
                bi = rng.integers(0, len(blocks), ns)
                seeded = blocks[bi] | X[:ns]
                # trim seeded rows back to their size: drop the lowest-logit non-block events
                over = seeded.sum(1) - sizes[:ns]
                for r in np.flatnonzero(over > 0):
                    free = np.flatnonzero(seeded[r] & ~blocks[bi[r]])
                    drop = free[np.argsort(theta[free])[: over[r]]]
                    seeded[r, drop] = False
                X[:ns] = self._canon(seeded)
            X = _unique(X)
            X = X[(X.sum(1) >= 1) & (X.sum(1) <= cap)]
            if not len(X):
                stale += 1
                continue
            sc = self._ghat(X)
            ch = pick(X, sc, min(p["e_batch"], target - self.native.calls))
            if not ch:
                stale += 1
                continue
            stale = 0
            for i in ch:
                self._nobj(X[i])
            self._refit()
            ev = sorted(((self.sign * self.native.cache[k.tobytes()], k) for k in self.native.order if 1 <= k.sum() <= cap),
                        key=lambda zz: -zz[0])
            ne = max(p["e_batch"], int(round(p["e_elite"] * len(ev))))
            el = np.stack([k for _, k in ev[:ne]]).astype(float)
            top = X[np.argsort(-sc)[: p["e_screen_elite"]]].astype(float)
            w = np.concatenate([np.ones(len(el)), np.full(len(top), 0.25)])
            pi = (w[:, None] * np.concatenate([el, top])).sum(0) / w.sum()
            pi = np.clip(pi, p["e_clip"], 1 - p["e_clip"])
            theta = (1 - p["e_smooth"]) * theta + p["e_smooth"] * np.log(pi / (1 - pi))
            hist = np.bincount(np.clip(el.sum(1).astype(int), 1, cap) - 1, minlength=cap).astype(float)
            q = (1 - p["e_smooth"]) * q + p["e_smooth"] * (hist + 0.5) / (hist + 0.5).sum()
        self._refit()

    def _phase_l(self, cap):
        """Packet local search to convergence (no native forwards per step): from the l_starts best Jaccard-diverse
        natively evaluated sets, repeatedly take the packet(+ridge)-best add / remove / swap / synergy-block move
        (optionally the at-cap block-swaps and ejections) while it improves the predicted objective; each local
        optimum is then evaluated natively. With exact per-context tables the predicted objective is the model's."""
        ev = sorted(((self.sign * self.native.cache[k.tobytes()], j) for j, k in enumerate(self.native.order)
                     if 1 <= k.sum() <= cap), reverse=True)
        starts = []
        for _, j in ev:
            x = self.native.order[j]
            if any((x & y).sum() >= self.p["l_jaccard"] * max((x | y).sum(), 1) for y in starts):
                continue
            starts.append(x)
            if len(starts) >= self.p["l_starts"]:
                break
        for x in starts:
            g = self._ghat(x[None])[0]
            for _ in range(self.p["l_steps"]):
                M = self._moves(x, cap)
                if self.p["l_capswap"]:
                    cs = self._capswap_moves(x, cap)
                    M = _unique(np.concatenate([M, cs])) if len(cs) else M
                if not len(M):
                    break
                sc = self._ghat(M)
                i = int(np.argmax(sc))
                if sc[i] <= g + 1e-9:
                    break
                x, g = M[i], sc[i]
            if not self.native.seen(x) and self.native.calls < self.p["budget"]:
                self._nobj(x)
        self._refit()

    def _phase_h(self, case, N, cap):
        """1-hop layer screen. A 1-hop event is a root's top-layer slot: flipping it removes (or restores) the slot
        and its whole lower context at once, so effects couple most strongly across the 1-hop layer (top-layer
        softmax over slots; for TGN also the head/mask-window coupling). When the 1-hop-only sets of the largest
        sizes <= min(cap, n1) number at most h_enum_max, score them all with the packet scorer (+ridge) and natively
        evaluate the h_evals best under a Jaccard diversity filter; phase C can then add 2-hop events to them."""
        from math import comb
        from itertools import combinations
        one, _, _ = hop_structure(case, N)
        n1 = len(one)
        sizes, acc = [], 0
        for k in range(min(cap, n1), 0, -1):
            if acc + comb(n1, k) > self.p["h_enum_max"]:
                break
            acc += comb(n1, k)
            sizes.append(k)
        if not sizes:
            return
        X = np.zeros((acc, N), bool)
        r = 0
        for k in sizes:
            for c in combinations(range(n1), k):
                X[r, one[list(c)]] = True
                r += 1
        X = _unique(self._canon(X))
        X = X[X.any(1)]
        sc = self._ghat(X)
        chosen = []
        for i in np.argsort(-sc):
            if len(chosen) >= self.p["h_evals"] or self.native.calls >= self.p["budget"]:
                break
            x = X[i]
            if self.native.seen(x):
                continue
            if chosen:
                R = X[chosen]
                inter, union = (R & x).sum(1), (R | x).sum(1)
                if np.any(inter >= self.p["h_jaccard"] * np.maximum(union, 1)):
                    continue
            chosen.append(i)
            self._nobj(x)
        self._refit()

    def _ctx_gains(self, case, N):
        """Context-conditioned single-event effects (still additive, no interactions): a 2-hop
        event's gain is g({c, e}) - g({c}) for its best connecting 1-hop event c."""
        one, two, A = self._hop_structure(case, N)
        gain = self.single_gain.copy()
        pairs, owner, conn = [], [], []
        for j, e in enumerate(two):
            for c in one[A[j]]:
                r = np.zeros(N, bool); r[[c, e]] = True
                pairs.append(r); owner.append(j); conn.append(c)
        if pairs:
            P = np.stack(pairs)
            gp = self.sign * np.concatenate([self.eng.predict(torch.as_tensor(P[i:i + 2048])).double().cpu().numpy()
                                             for i in range(0, len(P), 2048)])
            d = gp - (self.obj0 + self.single_gain[np.array(conn)])
            best = np.full(len(two), -np.inf)
            np.maximum.at(best, np.array(owner), d)
            gain[two] = np.where(np.isfinite(best), best, gain[two])
        return gain

    def _routes(self, N):
        """Signed per-route effects (objective units) and cancellation index
        sum|route effects| - |net effect| per event (diagnostic, reported)."""
        eng = self.eng
        if self.p["scorer"] != "packets" and self.backbone == "tgn":
            pass
        own = eng.own_idx.cpu().numpy()
        kept_all = eng.kept_of(torch.zeros(1, N, dtype=torch.bool, device=eng.device))[0]
        locs, kepts, owner = [], [], []
        for c in range(own.shape[0]):
            for j in range(own.shape[1]):
                if own[c, j] >= 0:
                    loc = torch.zeros(eng.C, packets.K, device=eng.device)
                    loc[c, j] = 1.0
                    locs.append(loc); kepts.append(kept_all.clone()); owner.append(int(own[c, j]))
        for e in sorted(set(int(v) for v in eng.slot_event[eng.slot_event >= 0].ravel())):
            kp = kept_all.clone()
            kp[e] = ~kp[e]
            locs.append(torch.zeros(eng.C, packets.K, device=eng.device)); kepts.append(kp); owner.append(e)
        abs_sum, n_routes = np.zeros(N), np.zeros(N, int)
        if locs:
            v = [eng.predict_local(torch.stack(locs[i:i + 512]), torch.stack(kepts[i:i + 512])).double().cpu().numpy()
                 for i in range(0, len(locs), 512)]
            eff = self.sign * np.concatenate(v) - self.obj0
            for e, d in zip(owner, eff):
                abs_sum[e] += abs(d)
                n_routes[e] += 1
        return abs_sum, abs_sum - np.abs(self.single_gain), n_routes

    def explain(self, case, forward):
        """Explain one target. case: candidates, target, hops, floor_caps (Ec); forward(kept event ids) -> logit."""
        began = time.perf_counter()
        cands = np.asarray(case["candidates"], dtype=np.int64)
        N = len(cands)
        cap = case["floor_caps"][str(self.phi)]
        order = self.p["order"] if self.backbone == "tgat" else self.p.get("tgn_order", 1)
        self.eng = packets.engine_for(self.model, case, self.mode, self.p["device"], order=order,
                                      bidir=bool(self.p["bidir"]) and self.backbone == "tgat",
                                      fast=bool(self.p["fast_tgn"]), fast_pairs=bool(self.p["tgn_pairs"]),
                                      tgn_bidir=int(self.p["tgn_bidir"]), mobius=bool(self.p["mobius"]),
                                      exact=bool(self.p["exact"]))
        self.native = NativeEval(forward, case["candidates"], self.mode, self.p["budget"])
        self.w, self.b = None, 0.0
        self.dctx = None
        if self.p["density_feats"] and self.mode == "keep":
            own = self.eng.own_idx.cpu().numpy()
            dense = (own >= 0).sum(1) >= 3                       # contexts that can exceed 2 kept
            self.dctx = np.where(own[dense] >= 0, own[dense], N)  # -1 -> padding column N
        self._gcache = {}
        self.hop = self._hop_structure(case, N) if self.p["canon"] else None
        z = np.zeros((1, N), bool)
        self.obj0 = float(self.sign * self.eng.predict(torch.as_tensor(z)).double().cpu()[0])
        singles = self.sign * self.eng.predict(torch.eye(N, dtype=torch.bool)).double().cpu().numpy()
        self.single_gain = singles - self.obj0
        if self.p["scorer"] == "additive_ctx" and self.mode == "keep":
            self.single_gain = self._ctx_gains(case, N)
        # synergy blocks (predicted pair interactions under the chosen scorer)
        self.pairs = np.zeros((0, 2), np.int64)
        if N >= 2 and cap >= 2 and self.p["pair_blocks"] > 0:
            ii, jj = np.triu_indices(N, 1)
            P = np.zeros((len(ii), N), bool)
            P[np.arange(len(ii)), ii] = True
            P[np.arange(len(ii)), jj] = True
            gp = self._g(P)
            syn = gp - self.obj0 - self.single_gain[ii] - self.single_gain[jj]
            # rank by predicted synergy, ties (all of them under the additive
            # ablation) broken by the predicted pair objective
            top = np.lexsort((-gp, -np.round(syn, 9)))[: self.p["pair_blocks"]]
            self.pairs = np.stack([ii[top], jj[top]], 1)
        self.blocks = self._make_blocks(N, cap)
        pool_M, pool_s = self._beam(N, cap)
        t_beam = time.perf_counter() - began
        full_obj = None
        phase_calls, phase_t = {}, {"setup": t_beam}
        tick = [time.perf_counter()]

        def lap(name):
            now = time.perf_counter()
            phase_t[name] = now - tick[0]
            tick[0] = now
        try:
            full_obj = self.sign * self.native.full()
            empty_ok = bool(self.p["allow_empty"]) and self.mode == "keep"
            if empty_ok:
                self._nobj(np.zeros(N, bool))          # the empty explanation, one counted native forward
            if "H" in self.p["phases"]:
                self._phase_h(case, N, cap)
            phase_calls["H"] = self.native.calls
            lap("H")
            if "E" in self.p["phases"]:
                self.hop = self._hop_structure(case, N)
                self._phase_e(case, N, cap, np.random.default_rng(int(case["target"][3])))
            phase_calls["E"] = self.native.calls
            lap("E")
            if "L" in self.p["phases"]:
                self._phase_l(cap)
            phase_calls["L"] = self.native.calls
            lap("L")
            if "A" in self.p["phases"]:
                self._eval_top(pool_M, pool_s, self.p["initial_evals"])
                self._refit()
            phase_calls["A"] = self.native.calls
            lap("A")
            if "B" in self.p["phases"]:
                x = np.zeros(N, bool)
                x_obj = self.obj0                 # g exact at the empty set
                for _ in range(cap):
                    M = self._moves(x, cap, swaps=False)
                    M = M[M.sum(1) > x.sum()]
                    if not len(M):
                        break
                    sc = x_obj + self._ghat(M) - self._ghat(x[None])[0]
                    self._eval_top(M, sc, self.p["greedy_m"])
                    self._refit()
                    got = [(self.sign * self.native.cache[m.tobytes()], i) for i, m in enumerate(M) if self.native.seen(m)]
                    if not got:
                        break
                    x_obj, i = max(got)
                    x = M[i].copy()
            phase_calls["B"] = self.native.calls
            lap("B")
            swept = set()
            move_cache, pool_F = {}, None
            self._lns_cache = {}
            lns_rng = np.random.default_rng(int(case["target"][3]) + 1)
            while "C" in self.p["phases"]:
                ev = sorted(((self.sign * self.native.cache[k.tobytes()], j) for j, k in enumerate(self.native.order)
                             if 1 <= k.sum() <= cap), reverse=True)
                if self.p["c_sweep"] and ev:
                    top = self.native.order[ev[0][1]]
                    if top.tobytes() not in swept:
                        swept.add(top.tobytes())
                        Mt = self._moves(top, cap)
                        Mt = Mt[[not self.native.seen(m) for m in Mt]] if len(Mt) else Mt
                        if 0 < len(Mt) <= self.p["budget"] - self.native.calls:
                            self._eval_top(Mt, ev[0][0] + self._ghat(Mt) - self._ghat(top[None])[0], len(Mt))
                            self._refit()
                            continue
                parts, scores = [], []
                chosen = []
                for val, j in ev:
                    if len(chosen) >= self.p["incumbents"]:
                        break
                    cand = self.native.order[j]
                    if self.p["c_diverse"] and any(
                            (cand & c).sum() / max((cand | c).sum(), 1) >= self.p["c_diverse"] for _, c in chosen):
                        continue
                    chosen.append((val, cand))
                for val, inc in chosen:
                    key = inc.tobytes()
                    if key not in move_cache:                # moves depend only on the incumbent
                        mv = self._moves(inc, cap)
                        if self.p["c_capswap"]:
                            cs = self._capswap_moves(inc, cap)
                            mv = _unique(np.concatenate([mv, cs])) if len(cs) else mv
                        move_cache[key] = mv
                    M = move_cache[key]
                    if self.p["c_lns"]:
                        Ml = self._lns_moves(inc, cap, lns_rng)
                        M = np.concatenate([M, Ml]) if len(M) else Ml
                    if len(M):
                        parts.append(M)
                        scores.append(val + self._ghat(M) - self._ghat(inc[None])[0])
                if len(pool_M):
                    if pool_F is None:                       # pool is fixed per case: features once
                        pool_F = self._feats(pool_M)
                    corr = np.zeros(len(pool_M)) if self.w is None else self.b + pool_F @ self.w
                    parts.append(pool_M); scores.append(pool_s + corr)
                M, sc = np.concatenate(parts), np.concatenate(scores)
                if self._eval_top(M, sc, self.p["local_m"]) == 0:
                    break
                self._refit()
        except Budget:
            pass
        lap("C")
        search_seconds = time.perf_counter() - began     # method time; diagnostics below excluded
        lo = 0 if (self.p["allow_empty"] and self.mode == "keep") else 1
        ev = [(self.sign * self.native.cache[k.tobytes()], j) for j, k in enumerate(self.native.order) if lo <= k.sum() <= cap]
        best_obj, j = max(ev)
        x = self.native.order[j]
        kept = self.native.kept(x)
        expl = kept if self.factual else sorted(map(int, cands[x]))
        # diagnostics
        X = np.stack([k for k in self.native.order if k.any()])
        nat = np.array([self.sign * self.native.cache[k.tobytes()] for k in X])
        sur = self._g(X)
        rk = lambda a: np.argsort(np.argsort(a))
        abs_sum, cancel, n_routes = self._routes(N)
        masked = (n_routes >= 2) & (cancel > 0.5 * abs_sum) & (abs_sum > 0.05)
        n_calls = self.native.calls
        partial, surr = int(self.eng.partial_calls), int(self.eng.surrogate_calls)
        # release per-case state (caches, engine tensors) before the next case
        self._gcache, self.native, self.eng, self.blocks, self.pairs = {}, None, None, None, None
        return {"method": self.name, "case_id": case["case_id"], "explanation": expl,
                "explanation_size": len(expl), "kept": kept, "native_fidelity": None,
                "full_forward_calls": n_calls,
                "partial_calls": partial, "surrogate_calls": surr,
                "seconds": time.perf_counter() - began, "beam_seconds": t_beam,
                "search_seconds": search_seconds, "phase_seconds": phase_t,
                "scorer": self.p["scorer"], "order": order, "cap": cap, "n_candidates": N,
                "pool_size": int(len(pool_M)), "phase_calls": phase_calls,
                "best_found_at_eval": int(j), "best_objective_logit": best_obj, "full_objective_logit": full_obj,
                "surrogate_mae_on_evaluated": float(np.mean(np.abs(sur - nat))),
                "surrogate_spearman_on_evaluated": float(np.corrcoef(rk(sur), rk(nat))[0, 1]) if len(nat) > 2 else None,
                "n_multi_route_events": int((n_routes >= 2).sum()), "n_masked_events": int(masked.sum()),
                "n_masked_in_explanation": int(masked[x].sum()), "empty_selected": bool(not x.any()), "params": self.p}
