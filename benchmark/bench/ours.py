"""Cancellation-guided search (CGS) and its matched non-cancellation ablation.

Both variants run IDENTICAL search code and budgets; only the set-level
predictor g differs:
  scorer="packets"  : packet surrogate (bench.packets): every event's signed
                      per-route packet changes are superposed per lower context
                      (first or second order) and pushed through the exact top
                      layer, so cancellation between an event's routes and
                      between events decides which sets are proposed.
  scorer="additive_ctx": as "additive", but in keep mode a 2-hop event's effect is
                      measured with a connecting 1-hop event kept (max over connectors),
                      since kept alone it is inert (secondary ablation, factual cells).
  scorer="additive" : net single-event effects summed (exact singletons from the
                      same engine): the cancellation component removed.

Search (v2):
  A. surrogate beam search (single-event and synergy-block moves) -> pool;
     natively evaluate the best-predicted pool sets;
  B. surrogate-pruned native greedy from the empty set: at each step only the
     top-m predicted moves are evaluated natively (difference-anchored at the
     current state's native value);
  C. surrogate-ranked local search (add/remove/swap/block) around the native
     incumbents until the full-forward budget is spent.
An online ridge residual correction (event indicators) is refit on all native
outcomes. Answer = best natively evaluated set, 1 <= size <= floor(phi*N).
Full forwards (incl. f(Gc)) <= budget; packet and surrogate computations are
counted separately.
"""
import contextlib
import io
import time

import numpy as np
import torch

from . import host, packets, paths

DEFAULTS = {
    "scorer": "packets",
    "order": 2,             # packet superposition order (TGAT)
    "tgn_order": 2,         # packet superposition order (TGN)
    "bidir": 0,             # TGAT keep mode: expand contexts >half kept around "all kept"
    "canon": 0,             # hop-canonical sets: clear flips of 2-hop events with no present connector
    "fast_tgn": 0,          # TGN surrogate: head-matched gathers + dense second-order (same predictions up to fp order)
    "tgn_pairs": 0,         # TGN surrogate: second-order term over flipped own-event pairs only (same sum up to fp order)
    "tgn_bidir": 0,         # TGN surrogate: second expansion around the complement state (1: contexts > half flipped;
                            # 2: delete mode only within 2 flips of the complement, where it is exact)
    "mobius": 0,            # TGAT surrogate: Mobius completion of the order-2 expansions (exact for equal attention weights)
    "allow_empty": 0,       # factual: natively evaluate the empty explanation (1 forward) and allow size 0 (protocol: 0 <= cap)
    # phase E (standalone): packet-screened cross-entropy search over event subsets
    "e_evals": 400,         # native evaluations spent in phase E
    "e_draws": 2048,        # sets drawn and packet-screened per round
    "e_batch": 8,           # native evaluations per round (packet-best draws under a diversity filter)
    "e_jaccard": 0.7,       # a draw is skipped if its Jaccard overlap with a chosen/evaluated set is >= this
    "e_seed_frac": 0.25,    # fraction of draws seeded with a packet-synergy or group block
    "e_elite": 0.1,         # elite fraction of the natively evaluated sets (at least e_batch)
    "e_screen_elite": 32,   # top screened draws added to the elite set at weight 0.25
    "e_smooth": 0.3,        # theta <- (1 - e_smooth) theta + e_smooth logit(elite frequency)
    "e_prior_samples": 128, # uniform contexts for the packet Banzhaf initialisation
    "e_mask": 0.5,          # weight of the standardised cancellation (masking) index in the initial logits
    "e_cap_mass": 0.6,      # CF: initial probability of drawing sets at the cap (rest uniform over 1..cap-1)
    "e_enum_max": 150000,   # exhaustive enumeration of all sets of size 1..cap when there are at most this many
    "density_feats": 0,     # keep mode: per-context kept-count excess features in the ridge residual
    "budget": 500,          # full native forwards per target, including f(Gc)
    "beam_width": 32,
    "pair_blocks": 64,
    "group_blocks": 1,      # redundancy groups: a root's 1-hop events, slots sharing a neighbour, a slot context's history
    "initial_evals": 20,
    "greedy_m": 6,
    "local_m": 10,
    "incumbents": 3,
    "ridge": 2.0,
    "chunk": 2048,
    "device": "cuda",
    "native_device": "cuda",
    "gpu_mem_fraction": 0.35,   # of 16 GB VRAM per worker process
    "phases": "ABC",
    # phase S: screened QIEA-style search on the native hop-aware observation prior
    "s_evals": 350,         # native evaluations spent in phase S
    "s_screen": 256,        # observations drawn and surrogate-screened per native evaluation
    "s_theta": 0.01,        # rotation (x pi) toward the agent best, as QIEA-TGX
    "s_hgate": 0.1,         # H-gate bound
    "s_prior_samples": 256, # prior draws used for the Banzhaf initialisation
    "s_prior_lambda": 0.15, # strength of the packet-Banzhaf prior on flip probabilities
    "s_size_mix": 0.0,      # fraction of screened draws with a per-draw size limit ~ U{1..cap}
    "s_size_mix_1hop": 0.0, # of those, fraction that also get a 1-hop limit ~ U{1..size limit}
    "s_block": 1,           # phase S: screens drawn (from the current qubits) and surrogate-scored per call
    "c_diverse": 0.0,       # phase C: incumbents pairwise Jaccard < c_diverse (0 = plain top-k)
    "c_sweep": 0,           # phase C: evaluate the best incumbent's whole 1-move neighbourhood if it fits the budget
    "c_capswap": 0,         # phase C: at-cap block-swap and 2-step ejection moves ranked by the scorer
    "c_eject_top": 10,      # 2-step ejection: follow-ups of the top-k 1-swaps ...
    "c_eject_adds": 20,     # ... over all removals x the top-k additions
}


class Budget(Exception):
    pass


class Native:
    """Counted native forwards (CPU, native get_prob) with de-duplication."""

    def __init__(self, model, case, mode, budget):
        self.model, self.case, self.mode, self.budget = model, case, mode, budget
        self.cands = np.asarray(case["candidates"], dtype=np.int64)
        self.cache, self.order, self.calls = {}, [], 0

    def kept(self, x):
        return sorted(map(int, self.cands[~x] if self.mode == "delete" else self.cands[x]))

    def _forward(self, kept):
        if self.calls >= self.budget:
            raise Budget
        self.calls += 1
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            v = self.model.get_prob(*host.inputs(self.case["target"]), edge_idx_preserve_list=kept, logit=True)
        return float(v.detach().cpu().view(-1)[0])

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


def _unique(M):
    if len(M) == 0:
        return M
    _, idx = np.unique(np.packbits(M, axis=1), axis=0, return_index=True)
    return M[np.sort(idx)]


class OursRunner:
    def __init__(self, variant, dataset, backbone, kind, phi, **params):
        self.variant, self.kind, self.phi = variant, kind, float(phi)
        self.p = dict(DEFAULTS, **params)
        if not torch.cuda.is_available():
            self.p["device"] = self.p["native_device"] = "cpu"
        else:
            # Hard per-process cap: on Windows the NVIDIA driver otherwise spills GPU
            # allocations beyond VRAM into system RAM (sysmem fallback). Fail fast instead.
            torch.cuda.set_per_process_memory_fraction(float(self.p["gpu_mem_fraction"]))
        self.backbone = backbone
        self.hop = None
        self.dctx = None
        # native forwards run on the same device as the baselines' search (CUDA by default)
        self.cfg, self.events, self.model = host.get_model(dataset, backbone, self.p["native_device"])
        self.factual, self.existed = paths.TYPES[kind]
        self.mode = "keep" if self.factual else "delete"
        self.sign = 1.0 if self.factual == self.existed else -1.0

    # ------------------------------------------------------------ scoring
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

    def _canon(self, M):
        """Hop-canonical form: a 2-hop event whose every connecting 1-hop event is absent from
        the evaluated graph is an exact no-op (recent-K, then filter/compact, no backfill), so its
        flip is cleared (keep mode: not kept; delete mode: not deleted)."""
        if not self.p["canon"] or self.hop is None or len(M) == 0:
            return M
        one, two, A = self.hop
        if not len(two) or not len(one):
            return M
        present1 = M[:, one] if self.mode == "keep" else ~M[:, one]
        ok = (present1.astype(np.int32) @ A.T.astype(np.int32)) > 0      # [B, |two|]
        M = M.copy()
        M[:, two] &= ok
        return M

    # -------------------------------------------------------------- moves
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

    # ------------------------------------------------------ phase S
    def _hop_structure(self, case, N):
        """1-hop / 2-hop positions and 2-hop->1-hop connectivity from the plan hop table."""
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

    def _observe(self, pflip, cap, M, rng, caps=None, caps1=None):
        """Vectorised replica of QIEA-TGX's hop-aware observation (random order,
        1-hop events first, a 2-hop event only if a 1-hop connector is kept, stop
        at the budget). pflip = probability that an observed event is flipped
        (deleted in CF, kept in factual). Returns flip matrix [M, N]."""
        one, two, A = self.hop
        N = len(pflip)
        X = np.zeros((M, N), bool)
        cf = self.mode == "delete"
        lim = np.full(M, cap) if caps is None else np.asarray(caps)       # per-draw size limit
        lim1 = lim if caps1 is None else np.minimum(np.asarray(caps1), lim)  # per-draw 1-hop limit
        # 1-hop phase
        o1 = np.argsort(rng.random((M, len(one))), 1)
        d1 = rng.random((M, len(one))) < pflip[one][o1]
        c1 = np.cumsum(d1, 1)
        d1 &= c1 <= lim1[:, None]
        f1 = np.zeros((M, len(one)), bool)
        np.put_along_axis(f1, o1, d1, 1)
        X[:, one] = f1
        used = f1.sum(1)
        if len(two):
            # connector present in the observed graph: kept (CF) / kept (factual)
            present1 = ~f1 if cf else f1
            ok = (present1.astype(np.int32) @ A.T.astype(np.int32)) > 0
            o2 = np.argsort(rng.random((M, len(two))), 1)
            d2 = (rng.random((M, len(two))) < pflip[two][o2]) & np.take_along_axis(ok, o2, 1)
            d2 &= (np.cumsum(d2, 1) + used[:, None]) <= lim[:, None]
            d2 &= (used < lim)[:, None]
            f2 = np.zeros((M, len(two)), bool)
            np.put_along_axis(f2, o2, d2, 1)
            X[:, two] = f2
        return self._canon(X)

    def _draw_caps(self, cap, rng):
        """Per-draw size limits for the screened pool: a fraction s_size_mix of the draws gets a
        uniform limit in 1..cap so that smaller sets reach the packet screen (None = all at cap)."""
        k = int(round(self.p["s_size_mix"] * self.p["s_screen"]))
        if k <= 0 or cap <= 1:
            return None, None
        caps = np.full(self.p["s_screen"], cap)
        caps[:k] = rng.integers(1, cap + 1, k)
        k1 = int(round(self.p["s_size_mix_1hop"] * k))
        if k1 <= 0:
            return caps, None
        caps1 = caps.copy()
        caps1[:k1] = rng.integers(1, caps[:k1] + 1)                  # few 1-hop events + their 2-hop events
        return caps, caps1

    def _banzhaf_prior(self, cap, rng):
        """Prior-conditioned packet Banzhaf value of flipping each event:
        b_i = E_{S~QIEA prior}[g(S + i) - g(S)] (masked/redundant events gain credit
        only in context). Under the additive scorer this equals the single gain."""
        N = len(self.single_gain)
        S = self._observe(np.full(N, 0.5), max(cap - 1, 0), self.p["s_prior_samples"], rng)
        gS = self._g(S)
        b = np.zeros(N)
        rows_i, cols_i = np.nonzero(~S)                  # (sample, event) pairs with the event unflipped
        if len(rows_i):
            T = S[rows_i].copy()
            T[np.arange(len(rows_i)), cols_i] = True
            gain = self._g(T) - gS[rows_i]               # one batched surrogate pass (chunked in _g)
            np.add.at(b, cols_i, gain)
            cnt = np.bincount(cols_i, minlength=N)
            b = np.where(cnt > 0, b / np.maximum(cnt, 1), 0.0)
        return b

    def _phase_s(self, case, N, cap, rng):
        self.hop = self._hop_structure(case, N)
        b = self._banzhaf_prior(cap, rng)
        z = (b - b.mean()) / (b.std() + 1e-9)
        pflip = np.clip(0.5 + self.p["s_prior_lambda"] * z, 0.1, 0.9)
        # QIEA amplitudes: keep probability sin^2(Q); flip prob for CF = 1-keep, factual = keep
        keep = (1 - pflip) if self.mode == "delete" else pflip
        Q = np.arcsin(np.sqrt(keep))
        lo, hi = np.arccos(np.sqrt(1 - self.p["s_hgate"])), np.arccos(np.sqrt(self.p["s_hgate"]))
        theta = self.p["s_theta"] * np.pi
        best_x, best_v = None, -np.inf
        target = self.native.calls + self.p["s_evals"]
        stale = 0
        blk, pending = max(1, int(self.p["s_block"])), []
        while self.native.calls < target and stale < 20:
            if blk == 1:
                kp = np.sin(Q) ** 2
                pf = (1 - kp) if self.mode == "delete" else kp
                X = _unique(self._observe(pf, cap, self.p["s_screen"], rng, *self._draw_caps(cap, rng)))
                X = X[(X.sum(1) >= 1)]
                X = X[[not self.native.seen(x) for x in X]]
                gX = None
            else:
                if not pending:
                    # blk screens from the current qubits, packet-scored in one surrogate call
                    kp = np.sin(Q) ** 2
                    pf = (1 - kp) if self.mode == "delete" else kp
                    Gs = [_unique(self._observe(pf, cap, self.p["s_screen"], rng, *self._draw_caps(cap, rng)))
                          for _ in range(blk)]
                    Gs = [G[G.sum(1) >= 1] for G in Gs]
                    gv = self._g(np.concatenate(Gs))
                    off = np.cumsum([0] + [len(G) for G in Gs])
                    pending = [(Gs[i], gv[off[i]:off[i + 1]]) for i in range(blk)]
                X, gX = pending.pop(0)
                new = np.array([not self.native.seen(x) for x in X], bool)
                X, gX = X[new], gX[new]
            if not len(X):
                stale += 1
                continue
            stale = 0
            sc = self._ghat(X) if gX is None else gX + self._corr(X)
            x = X[int(np.argmax(sc))]
            v = self._nobj(x)
            if best_x is not None and v < best_v:
                # rotate the qubits of differing bits toward the agent best (QIEA rule)
                kb = ~best_x if self.mode == "delete" else best_x     # best genome: kept indicator
                kx = ~x if self.mode == "delete" else x
                Q = Q + theta * (kb.astype(float) - kx.astype(float))
                Q = np.clip(Q, lo, hi)
            if v > best_v:
                best_x, best_v = x.copy(), v
            if (self.native.calls % 25) == 0:
                self._refit()
        self._refit()

    # ------------------------------------------------------ phase E (standalone)
    def _sample_sets(self, logits, cap, M, rng, sizes):
        """M subsets by Gumbel-top-k without replacement: row i keeps the sizes[i] events with the largest
        logits + Gumbel noise; then hop-canonical clean-up (no-op 2-hop flips cleared)."""
        N = len(logits)
        g = logits[None] + rng.gumbel(size=(M, N))
        rank = np.argsort(np.argsort(-g, axis=1), axis=1)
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
            """Up to m rows of X by descending sc, skipping rows too close (Jaccard) to chosen or evaluated sets."""
            ev = E()
            chosen = []
            for i in np.argsort(-sc):
                x = X[i]
                if self.native.seen(x):
                    continue
                ref = np.concatenate([ev] + [X[chosen]]) if chosen else ev
                if len(ref):
                    inter = (ref & x).sum(1)
                    union = (ref | x).sum(1)
                    if np.any(inter >= p["e_jaccard"] * np.maximum(union, 1)):
                        continue
                chosen.append(i)
                if len(chosen) >= m:
                    break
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
            pi = np.clip(pi, 0.02, 0.98)
            theta = (1 - p["e_smooth"]) * theta + p["e_smooth"] * np.log(pi / (1 - pi))
            hist = np.bincount(np.clip(el.sum(1).astype(int), 1, cap) - 1, minlength=cap).astype(float)
            q = (1 - p["e_smooth"]) * q + p["e_smooth"] * (hist + 0.5) / (hist + 0.5).sum()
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

    # --------------------------------------------------------------- run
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

    def run_case(self, case):
        began = time.perf_counter()
        cands = np.asarray(case["candidates"], dtype=np.int64)
        N = len(cands)
        cap = case["floor_caps"][str(self.phi)]
        order = self.p["order"] if self.backbone == "tgat" else self.p.get("tgn_order", 1)
        self.eng = packets.engine_for(self.model, case, self.mode, self.p["device"], order=order,
                                      bidir=bool(self.p["bidir"]) and self.backbone == "tgat",
                                      fast=bool(self.p["fast_tgn"]), fast_pairs=bool(self.p["tgn_pairs"]),
                                      tgn_bidir=int(self.p["tgn_bidir"]), mobius=bool(self.p["mobius"]))
        self.native = Native(self.model, case, self.mode, self.p["budget"])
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
            if "S" in self.p["phases"]:
                self._phase_s(case, N, cap, np.random.default_rng(int(case["target"][3])))
            phase_calls["S"] = self.native.calls
            lap("S")
            if "E" in self.p["phases"]:
                self.hop = self._hop_structure(case, N)
                self._phase_e(case, N, cap, np.random.default_rng(int(case["target"][3])))
            phase_calls["E"] = self.native.calls
            lap("E")
            if "P" in self.p["phases"]:
                from .screened_plus import run_phase_p
                run_phase_p(self, case, N, cap, np.random.default_rng(int(case["target"][3])))
            phase_calls["P"] = self.native.calls
            lap("P")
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
        return {"method": self.variant, "case_id": case["case_id"], "explanation": expl,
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
