"""First-order packet surrogates for native TGAT and TGN (2 layers, K=10).

A "packet" is one lower-layer context (node, time) whose state an event can
change: a root self-context (TGAT only), or the context of a root's 1-hop slot
(the neighbour endpoint at the slot event's time). Each event's effect is
decomposed into signed per-head attention-output changes of every context that
contains it (its routes), plus the exact removal/insertion of its own top-layer
slot. A set of flips is predicted by superposing the per-context packet changes
and pushing the result through the exact remaining computation (fc, LayerNorm,
merger, top-layer attention with native slot compaction and, for TGN, the
native head/mask coupling, and the decoder).

Exact for the empty set, every singleton, and any set that flips at most one
event per lower context. Within-context multi-flips are first-order (the only
approximation), or second order with order=2; with exact=True every own-event
subset of every context (at most 2^K) is tabulated and the surrogate is exact. The surrogate never computes exact lower-layer softmax
renormalisation for multi-flip contexts; native forwards do that and are
counted separately.

mode="delete": base = all candidates kept, a flip deletes (counterfactual).
mode="keep":   base = no candidate kept, a flip keeps (factual).
"""
import numpy as np
import torch

K = 10


def _model_device(model):
    return next(model.parameters()).device


def _neighbors(model, nodes, times):
    n, e, t = model.ngh_finder.get_temporal_neighbor(np.asarray(nodes), np.asarray(times), num_neighbors=K)
    return n, e, t


class _Base:
    def __init__(self, model, case, mode, device):
        assert mode in ("delete", "keep")
        self.model, self.case, self.mode = model, case, mode
        self.device = torch.device(device)
        self.cands = np.asarray(case["candidates"], dtype=np.int64)
        self.N = len(self.cands)
        self.pos = {int(e): i for i, e in enumerate(self.cands)}
        self.target = case["target"]
        self.t = float(self.target[2])
        self.partial_calls = 0      # lower-context attention evaluations (variants x masks)
        self.surrogate_calls = 0    # sets scored by the surrogate

    def kept_of(self, flips):
        """flips: bool [B, N] -> kept indicator [B, N]."""
        return ~flips if self.mode == "delete" else flips

    # ------------------------------------------------------------- helpers
    def _own_table(self, own_events, n_ctx):
        """Local own-event index table: own_idx[c, j] = candidate position or -1."""
        idx = np.full((n_ctx, K), -1, dtype=np.int64)
        for c, evs in enumerate(own_events):
            for j, e in enumerate(evs):
                idx[c, j] = self.pos[int(e)]
        return torch.as_tensor(idx, device=self.device)

    def _flip_local(self, flips, own_idx):
        """flips [B, N] bool -> [B, C, K] float indicators of own-event flips."""
        safe = own_idx.clamp(min=0)
        loc = flips[:, safe]                      # [B, C, K]
        return (loc & (own_idx >= 0)[None]).float()

    def _subset_variants(self, base_all_kept):
        """Every own-event subset of every lower context (exact tables): per context c with n own events, the
        2^n kept-indicator rows, row index = bitmask of the own events FLIPPED from the base state (bit j = own
        event j). Returns (ctx [V], code [V], kept_local [V, K] bool)."""
        ctx, code, kept = [], [], []
        for c, own in enumerate(self.ctx_own):
            n = len(own["events"])
            codes = np.arange(1 << n)
            flip = ((codes[:, None] >> np.arange(n)[None]) & 1).astype(bool)
            kl = np.zeros((len(codes), K), bool)
            kl[:, :n] = ~flip if base_all_kept else flip
            ctx.append(np.full(len(codes), c)); code.append(codes); kept.append(kl)
        return np.concatenate(ctx), np.concatenate(code), np.concatenate(kept)

    def _compact(self, ctx, kept):
        """Left-aligned compaction of kept own events (as the native neighbourhood without the removed events):
        nodes/events/dts [V, K] and pad mask [V, K]."""
        V = len(ctx)
        own_n = np.zeros((self.C, K), np.int64); own_e = np.zeros((self.C, K), np.int64)
        own_dt = np.zeros((self.C, K), np.float32); pad_dt = np.zeros(self.C, np.float32)
        for c, own in enumerate(self.ctx_own):
            n = len(own["events"])
            own_n[c, :n], own_e[c, :n], own_dt[c, :n] = own["nodes"], own["events"], own["dt"]
            pad_dt[c] = own["pad_dt"]
        order = np.argsort(~kept, axis=1, kind="stable")          # kept positions first, original order
        cnt = kept.sum(1)
        live = np.arange(K)[None] < cnt[:, None]
        rows = ctx[:, None]
        nodes = np.where(live, own_n[rows, order], 0)
        evs = np.where(live, own_e[rows, order], 0)
        dts = np.where(live, own_dt[rows, order], pad_dt[ctx][:, None]).astype(np.float32)
        return nodes, evs, dts, nodes == 0


class TGATPackets(_Base):
    def __init__(self, model, case, mode="delete", device="cuda", order=1, bidir=False, exact=False):
        super().__init__(model, case, mode, device)
        self.order, self.bidir, self.exact = order, bidir, exact
        m = model
        assert m.num_layers == 2 and type(m.attn_model_list[0]).__name__ == "AttnModel"
        dev = self.device
        self.node_emb = m.node_raw_embed.detach().to(dev)
        self.edge_emb = m.edge_raw_embed.detach().to(dev)
        self.layers = [self._weights(a) for a in m.attn_model_list]
        roots = [int(self.target[0]), int(self.target[1])]
        rn, re, rt = _neighbors(m, roots, [self.t, self.t])
        # contexts: 0,1 root self contexts; then distinct slot contexts; last = padding context
        ctx_keys, ctx_own, ctx_time64 = [], [], []
        self.slot_ctx = np.full((2, K), -1, dtype=np.int64)
        self.slot_event = np.full((2, K), -1, dtype=np.int64)
        self.slot_time = np.zeros((2, K), dtype=np.float32)
        for r in range(2):
            valid = rn[r] != 0
            evs = re[r][valid]
            assert all(int(e) in self.pos for e in evs)
            ctx_keys.append(("root", r))
            ctx_own.append(self._own_list(roots[r], np.float64(self.t), root=True))
            ctx_time64.append(("root", r))
        key_to_ctx = {}
        for r in range(2):
            for s in range(K):
                if rn[r][s] == 0:
                    continue
                key = (int(rn[r][s]), float(rt[r][s]))
                if key not in key_to_ctx:
                    key_to_ctx[key] = len(ctx_keys)
                    ctx_keys.append(key)
                    ctx_own.append(self._own_list(int(rn[r][s]), np.float32(rt[r][s]), root=False))
                self.slot_ctx[r, s] = key_to_ctx[key]
                self.slot_event[r, s] = self.pos[int(re[r][s])]
                self.slot_time[r, s] = rt[r][s]
        self.pad_ctx = len(ctx_keys)
        ctx_own.append({"nodes": np.zeros(0, np.int64), "events": np.zeros(0, np.int64), "dt": np.zeros(0, np.float32),
                        "src": 0, "pad_dt": np.float32(0.0)})
        self.C = len(ctx_own)
        self.ctx_own = ctx_own
        self.own_idx = self._own_table([c["events"] for c in ctx_own], self.C)
        self._precompute_lower()
        self._precompute_top(rn, re, rt)

    # native-replica pieces ------------------------------------------------
    def _weights(self, a):
        mh = a.multi_head_target
        return {"a": a, "mh": mh, "H": mh.n_head, "dk": mh.d_k, "dv": mh.d_v, "temp": mh.attention.temperature}

    def _own_list(self, node, tau, root):
        n, e, t = _neighbors(self.model, [node], [tau])
        valid = n[0] != 0
        if root:   # root cut time is float64 in native tem_conv
            dt = (np.asarray([tau], dtype=np.float64)[:, None] - t)[0][valid].astype(np.float32)
            pad_dt = np.float32(np.float64(tau) - 0.0)
        else:      # recursive neighbour times are float32
            dt = (np.asarray([tau], dtype=np.float32)[:, None] - t)[0][valid].astype(np.float32)
            pad_dt = np.float32(np.float32(tau) - np.float32(0.0))
        assert all(int(x) in self.pos for x in e[0][valid])
        return {"nodes": n[0][valid].astype(np.int64), "events": e[0][valid].astype(np.int64), "dt": dt,
                "src": int(node), "pad_dt": pad_dt}

    def _tenc(self, dt):
        """Native TimeEncode evaluated on the native model's own device (identical to the
        native forward that scores sets), then moved to the surrogate device."""
        x = dt.detach().to(_model_device(self.model), torch.float32)
        shp = x.shape
        out = self.model.time_encoder(x.reshape(-1, 1)).reshape(*shp, -1)
        return out.to(self.device)

    def _heads(self, L, q_in, k_in, mask):
        """Replica of MultiHeadAttention up to the per-head outputs.
        q_in [B,1,D], k_in [B,K,D], mask [B,K] bool (True=pad). Returns [B,H,dv]."""
        mh = L["mh"]
        B, H, dk, dv = q_in.shape[0], L["H"], L["dk"], L["dv"]
        w_q, w_k, w_v = (x.weight.detach().to(self.device) for x in (mh.w_qs, mh.w_ks, mh.w_vs))
        q = (q_in @ w_q.T).view(B, 1, H, dk).permute(0, 2, 1, 3)           # [B,H,1,dk]
        k = (k_in @ w_k.T).view(B, K, H, dk).permute(0, 2, 1, 3)
        v = (k_in @ w_v.T).view(B, K, H, dv).permute(0, 2, 1, 3)
        att = (q @ k.transpose(-1, -2)) / L["temp"]
        att = att.masked_fill(mask[:, None, None, :], -1e10).softmax(-1)
        return (att @ v)[:, :, 0, :]                                          # [B,H,dv]

    def _finish(self, L, heads, q_in, src):
        """fc + LayerNorm(+q residual) + merger. heads [B,H,dv], q_in [B,1,D], src [B,F]."""
        mh, a = L["mh"], L["a"]
        out = heads.reshape(heads.shape[0], -1)
        out = torch.nn.functional.linear(out, mh.fc.weight.to(self.device), mh.fc.bias.to(self.device))
        out = torch.nn.functional.layer_norm(out + q_in[:, 0], mh.layer_norm.normalized_shape,
                                             mh.layer_norm.weight.to(self.device), mh.layer_norm.bias.to(self.device),
                                             mh.layer_norm.eps)
        mg = a.merger
        h = torch.relu(torch.nn.functional.linear(torch.cat([out, src], 1), mg.fc1.weight.to(self.device), mg.fc1.bias.to(self.device)))
        return torch.nn.functional.linear(h, mg.fc2.weight.to(self.device), mg.fc2.bias.to(self.device))

    def _ctx_inputs(self, c, kept_local):
        """Keys/mask for context c with own events kept per bool vector (left-aligned compaction)."""
        own = self.ctx_own[c]
        sel = np.flatnonzero(kept_local)
        n = len(sel)
        nodes = np.zeros(K, np.int64)
        evs = np.zeros(K, np.int64)
        dts = np.full(K, own["pad_dt"], np.float32)
        nodes[:n] = own["nodes"][sel]
        evs[:n] = own["events"][sel]
        dts[:n] = own["dt"][sel]
        return nodes, evs, dts, nodes == 0

    def _expansion(self, base_all_kept):
        """(base_heads [C,H,dv], delta [C,K,H,dv], delta2 or None) of per-context
        head outputs expanded around a base own-event state (all kept / none kept);
        a flip toggles one own event (second order: two)."""
        L = self.layers[0]
        variants = []
        for c, own in enumerate(self.ctx_own):
            n = len(own["events"])
            base = np.ones(n, bool) if base_all_kept else np.zeros(n, bool)
            variants.append((c, base.copy()))
            for j in range(n):
                v = base.copy(); v[j] = ~v[j]
                variants.append((c, v))
            if self.order >= 2:
                for j in range(n):
                    for k2 in range(j + 1, n):
                        v = base.copy(); v[j] = ~v[j]; v[k2] = ~v[k2]
                        variants.append((c, v))
        nodes, evs, dts, masks, srcs = [], [], [], [], []
        for c, kl in variants:
            a, b, d, mk = self._ctx_inputs(c, kl)
            nodes.append(a); evs.append(b); dts.append(d); masks.append(mk); srcs.append(self.ctx_own[c]["src"])
        dev = self.device
        nodes = torch.as_tensor(np.stack(nodes), device=dev)
        evs = torch.as_tensor(np.stack(evs), device=dev)
        dts = torch.as_tensor(np.stack(dts), device=dev)
        masks = torch.as_tensor(np.stack(masks), device=dev)
        srcs = torch.as_tensor(np.asarray(srcs), device=dev)
        src_feat = self.node_emb[srcs]
        q_in = torch.cat([src_feat[:, None], torch.zeros_like(src_feat)[:, None], self._tenc(torch.zeros(len(srcs), 1, device=dev))], 2)
        k_in = torch.cat([self.node_emb[nodes], self.edge_emb[evs], self._tenc(dts)], 2)
        heads = self._heads(L, q_in, k_in, masks)
        self.partial_calls += len(variants)
        H, dv = L["H"], L["dv"]
        base_heads = torch.zeros(self.C, H, dv, device=dev)
        delta = torch.zeros(self.C, K, H, dv, device=dev)
        delta2 = torch.zeros(self.C, K, K, H, dv, device=dev) if self.order >= 2 else None
        i, starts = 0, []
        for c, own in enumerate(self.ctx_own):
            starts.append(i)
            n = len(own["events"])
            base_heads[c] = heads[i]
            for j in range(n):
                delta[c, j] = heads[i + 1 + j] - heads[i]
            i += 1 + n
            if self.order >= 2:
                for j in range(n):
                    for k2 in range(j + 1, n):
                        # second-order within-context packet interaction
                        delta2[c, j, k2] = heads[i] - heads[starts[-1] + 1 + j] - heads[starts[-1] + 1 + k2] + heads[starts[-1]]
                        i += 1
        self.ctx_q = q_in[starts]
        return base_heads, delta, delta2

    def _exact_table(self):
        """Exact per-context head outputs for every own-event subset: table [C, 2^K, H, dv] (all orders of the
        within-context packets; their Mobius transform). Rows of codes beyond 2^n_c are never indexed."""
        L, dev = self.layers[0], self.device
        ctx, code, kept = self._subset_variants(self.mode == "delete")
        nodes, evs, dts, masks = self._compact(ctx, kept)
        srcs = np.asarray([self.ctx_own[c]["src"] for c in range(self.C)])
        table = torch.zeros(self.C, 1 << K, L["H"], L["dv"], device=dev)
        for s in range(0, len(ctx), 8192):
            sl = slice(s, s + 8192)
            src_feat = self.node_emb[torch.as_tensor(srcs[ctx[sl]], device=dev)]
            q_in = torch.cat([src_feat[:, None], torch.zeros_like(src_feat)[:, None],
                              self._tenc(torch.zeros(len(src_feat), 1, device=dev))], 2)
            k_in = torch.cat([self.node_emb[torch.as_tensor(nodes[sl], device=dev)],
                              self.edge_emb[torch.as_tensor(evs[sl], device=dev)],
                              self._tenc(torch.as_tensor(dts[sl], device=dev))], 2)
            heads = self._heads(L, q_in, k_in, torch.as_tensor(masks[sl], device=dev))
            table[torch.as_tensor(ctx[sl], device=dev), torch.as_tensor(code[sl], device=dev)] = heads
        self.partial_calls += len(ctx)
        src_feat = self.node_emb[torch.as_tensor(srcs, device=dev)]
        self.ctx_q = torch.cat([src_feat[:, None], torch.zeros_like(src_feat)[:, None],
                                self._tenc(torch.zeros(self.C, 1, device=dev))], 2)
        self.pow2 = (2.0 ** torch.arange(K, device=dev)).float()
        self.c_ar = torch.arange(self.C, device=dev)
        return table

    def _precompute_lower(self):
        dev = self.device
        self.table = None
        if getattr(self, "exact", False):
            self.table = self._exact_table()
            self.base_heads, self.delta, self.delta2, self.alt = None, None, None, None
            self.ctx_src = self.node_emb[torch.as_tensor([o["src"] for o in self.ctx_own], device=dev)]
            return
        self.base_heads, self.delta, self.delta2 = self._expansion(self.mode == "delete")
        self.alt = None
        if self.mode == "keep" and self.bidir:
            self.alt = self._expansion(True)       # expansion around "all own events kept"
            self.n_own_c = torch.as_tensor([len(o["events"]) for o in self.ctx_own], device=dev, dtype=torch.float32)
            self.valid_local = (self.own_idx >= 0).float()
        self.ctx_src = self.node_emb[torch.as_tensor([o["src"] for o in self.ctx_own], device=dev)]

    def _precompute_top(self, rn, re, rt):
        dev = self.device
        self.top_dt = torch.zeros(2, K + 1, device=dev)
        self.top_e = torch.zeros(2, K + 1, dtype=torch.long, device=dev)
        for r in range(2):
            for s in range(K):
                if self.slot_ctx[r, s] >= 0:
                    self.top_dt[r, s] = float(np.float32(np.float64(self.t) - np.float64(rt[r][s])))
                    self.top_e[r, s] = int(re[r][s])
            self.top_dt[r, K] = float(np.float32(np.float64(self.t) - 0.0))   # padding slot
        self.slot_ctx_t = torch.as_tensor(np.where(self.slot_ctx >= 0, self.slot_ctx, self.pad_ctx), device=dev)
        self.slot_valid = torch.as_tensor(self.slot_ctx >= 0, device=dev)
        self.slot_event_t = torch.as_tensor(np.where(self.slot_event >= 0, self.slot_event, 0), device=dev)
        self.top_enc = self._tenc(self.top_dt)                        # [2, K+1, D]
        self.zero_enc = self._tenc(torch.zeros(1, 1))                 # [1, 1, D]

    # ------------------------------------------------------------ predict
    @torch.no_grad()
    def predict(self, flips):
        """flips: bool tensor [B, N] -> surrogate logits [B]."""
        flips = flips.to(self.device)
        return self.predict_local(self._flip_local(flips, self.own_idx), self.kept_of(flips))

    @torch.no_grad()
    def predict_local(self, loc, kept):
        """Route-level entry: loc [B,C,K] own-event flips per context (packets),
        kept [B,N] which events keep their own top-layer slot."""
        B = loc.shape[0]
        self.surrogate_calls += B
        L0, L1 = self.layers
        if self.table is not None:
            # exact: every own-event subset of every context is tabulated (no expansion, completion or bidir)
            code = (loc * self.pow2).sum(-1).long()                            # [B, C]
            heads = self.table[self.c_ar[None].expand(B, -1), code]            # [B, C, H, dv]
        else:
            first = torch.einsum("bck,ckhd->bchd", loc, self.delta)
            heads = self.base_heads[None] + first
        if self.table is None and self.delta2 is not None:
            heads = heads + torch.einsum("bcj,bck,cjkhd->bchd", loc, loc, self.delta2)
        mob = getattr(self, "mobius", False) and self.table is None
        if mob:
            # Mobius completion of the order-2 truncation, exact for equal attention weights
            n = loc.sum(-1)
            if self.mode == "keep":
                # around "none kept": mean over n kept = order-2 terms + (n-1)(n-2)/(2n) * sum of first-order deltas
                kap = ((n - 1) * (n - 2) / (2 * n.clamp(min=1))).clamp(min=0)
            else:
                # around "all kept" with d = n deleted of m own events: + [(m-1)/(m-d) - (m+d-3)/(m-2)] * sum
                m_ = (self.own_idx >= 0).sum(1).float()[None].expand_as(n)
                kap = (m_ - 1) / (m_ - n).clamp(min=1) - (m_ + n - 3) / (m_ - 2).clamp(min=1)
                kap = torch.where((n > 2) & (m_ > 2) & (n < m_), kap, torch.zeros_like(kap))
            heads = heads + kap[..., None, None] * first
        if self.alt is not None:
            # keep mode: expand contexts with more than half their own events kept
            # around "all kept" (flips = the deleted own events) instead of "none kept"
            bf, df, d2f = self.alt
            dl = self.valid_local[None] - loc
            first_f = torch.einsum("bck,ckhd->bchd", dl, df)
            hf = bf[None] + first_f
            if d2f is not None:
                hf = hf + torch.einsum("bcj,bck,cjkhd->bchd", dl, dl, d2f)
            if mob:
                # same completion around "all kept" with d deleted of n own events (zero for d <= 2)
                nn, d = self.n_own_c[None].expand_as(dl[..., 0]), dl.sum(-1)
                kap = (nn - 1) / (nn - d).clamp(min=1) - (nn + d - 3) / (nn - 2).clamp(min=1)
                hf = hf + torch.where((d > 2) & (nn > 2), kap, torch.zeros_like(kap))[..., None, None] * first_f
            use_f = (loc.sum(-1) > 0.5 * self.n_own_c[None])[..., None, None]
            heads = torch.where(use_f, hf, heads)
        Bc = B * self.C
        h1 = self._finish(L0, heads.reshape(Bc, L0["H"], L0["dv"]),
                          self.ctx_q[None].expand(B, -1, -1, -1).reshape(Bc, 1, -1),
                          self.ctx_src[None].expand(B, -1, -1).reshape(Bc, -1)).view(B, self.C, -1)
        outs = []
        for r in range(2):
            sk = self.slot_valid[r][None] & kept[:, self.slot_event_t[r]]        # [B,K] slot present
            order = torch.argsort((~sk).float() * 100 + torch.arange(K, device=self.device)[None].float(), dim=1)
            present = torch.gather(sk, 1, order)
            ctx = torch.where(present, self.slot_ctx_t[r][order], torch.full_like(order, self.pad_ctx))
            seq = torch.gather(h1, 1, ctx[..., None].expand(-1, -1, h1.shape[-1]))
            slot_i = torch.where(present, order, torch.full_like(order, K))
            slot_e = torch.where(present, self.top_e[r][order], torch.zeros_like(order))
            src = h1[:, r]
            src_t = self.zero_enc.expand(B, -1, -1)
            q_in = torch.cat([src[:, None], torch.zeros_like(src)[:, None], src_t], 2)
            k_in = torch.cat([seq, self.edge_emb[slot_e], self.top_enc[r][slot_i]], 2)
            hd = self._heads(L1, q_in, k_in, ~present)
            outs.append(self._finish(L1, hd, q_in, src))
        aff = self.model.affinity_score
        x = torch.cat(outs, 1)
        w1, b1, w2, b2 = (p.detach().to(self.device) for p in (aff.fc1.weight, aff.fc1.bias, aff.fc2.weight, aff.fc2.bias))
        return (torch.relu(x @ w1.T + b1) @ w2.T + b2).view(-1)


class TGNPackets(_Base):
    """Native TGN graph-attention embedding with frozen memory.

    Batch rows are [src, dst, neg=node 0]; head h of batch row b uses the padding
    mask of row (2b+h) mod B (native repeat(n_head) layout), at both layers
    (B=3 on top, B=30 below). Head outputs are cached per context, per own-event
    variant and per mask window m in 0..K, so mask routing under any flip set is
    exact; only within-context multi-flips are approximated (first order, or
    second order with order=2).
    """

    def __init__(self, model, case, mode="delete", device="cuda", order=1, bidir=False, exact=False):
        super().__init__(model, case, mode, device)
        self.order = order
        self.bidir = bidir
        self.exact = exact
        m = model
        emb = m.embedding_module
        assert m.num_layers == 2 and type(emb).__name__ == "GraphAttentionEmbedding"
        assert m.forbidden_memory_update and not m.memory_update_at_start
        dev = self.device
        self.x = (m.memory.memory.detach() + emb.node_features.detach()).to(dev)    # layer-0 features
        self.edge_feat = emb.edge_features.detach().to(dev)
        self.layers = [self._weights(a) for a in emb.attention_models]
        roots = [int(self.target[0]), int(self.target[1]), 0]
        rn, re, rt = _neighbors(m, roots, [self.t] * 3)
        assert (rn[2] == 0).all()
        ctx_own, key_to_ctx = [], {}
        self.slot_ctx = np.full((3, K), -1, dtype=np.int64)
        self.slot_event = np.full((3, K), -1, dtype=np.int64)
        for r in range(3):
            for s in range(K):
                if rn[r][s] == 0:
                    continue
                key = (int(rn[r][s]), float(rt[r][s]))
                if key not in key_to_ctx:
                    key_to_ctx[key] = len(ctx_own)
                    ctx_own.append(self._own_list(int(rn[r][s]), np.float32(rt[r][s])))
                self.slot_ctx[r, s] = key_to_ctx[key]
                self.slot_event[r, s] = self.pos[int(re[r][s])]
        self.pad_ctx = len(ctx_own)
        ctx_own.append(self._own_list(0, np.float32(0.0)))
        assert len(ctx_own[-1]["events"]) == 0
        self.C = len(ctx_own)
        self.ctx_own = ctx_own
        self.own_idx = self._own_table([c["events"] for c in ctx_own], self.C)
        self.n_own = torch.as_tensor([len(c["events"]) for c in ctx_own], device=dev)
        self._precompute_lower()
        self._precompute_top(rn, re, rt)

    def _weights(self, a):
        mh = a.multi_head_target
        d = mh.embed_dim
        w = {"a": a, "H": mh.num_heads, "hd": d // mh.num_heads,
             "wq": mh.q_proj_weight.detach().to(self.device), "wk": mh.k_proj_weight.detach().to(self.device),
             "wv": mh.v_proj_weight.detach().to(self.device), "b": mh.in_proj_bias.detach().to(self.device),
             "wo": mh.out_proj.weight.detach().to(self.device), "bo": mh.out_proj.bias.detach().to(self.device),
             "d": d}
        return w

    def _own_list(self, node, tau):
        n, e, t = _neighbors(self.model, [node], [tau])
        valid = n[0] != 0
        dt = (np.asarray([tau], dtype=np.float32)[:, None] - t)[0][valid].astype(np.float32)
        assert all(int(x) in self.pos for x in e[0][valid])
        return {"nodes": n[0][valid].astype(np.int64), "events": e[0][valid].astype(np.int64), "dt": dt,
                "src": int(node), "pad_dt": np.float32(np.float32(tau) - np.float32(0.0))}

    def _tenc(self, dt):
        """Native TGN TimeEncode (Linear(1,d) + cos) on CPU: large time deltas make
        cos() sensitive to the exact addmm rounding, so never re-implement it."""
        x = dt.detach().to(_model_device(self.model), torch.float32)
        shp = x.shape
        out = self.model.embedding_module.time_encoder(x.reshape(-1, 1)).reshape(*shp, -1)
        return out.to(self.device)

    def _heads(self, L, q_in, k_in, add_mask):
        """nn.MultiheadAttention replica up to per-head outputs.
        q_in [B,Dq], k_in [B,K,Dk], add_mask [B,H,K] additive. Returns [B,H,hd]."""
        H, hd, d = L["H"], L["hd"], L["d"]
        b = L["b"]
        q = (q_in @ L["wq"].T + b[:d]).view(-1, H, hd) * (hd ** -0.5)
        k = (k_in @ L["wk"].T + b[d:2 * d]).view(-1, K, H, hd).permute(0, 2, 1, 3)
        v = (k_in @ L["wv"].T + b[2 * d:]).view(-1, K, H, hd).permute(0, 2, 1, 3)
        att = torch.einsum("bhd,bhkd->bhk", q, k) + add_mask
        return torch.einsum("bhk,bhkd->bhd", att.softmax(-1), v)

    def _finish(self, L, heads, src):
        out = heads.reshape(heads.shape[0], -1) @ L["wo"].T + L["bo"]
        mg = L["a"].merger
        h = torch.relu(torch.nn.functional.linear(torch.cat([out, src], 1), mg.fc1.weight.to(self.device), mg.fc1.bias.to(self.device)))
        return torch.nn.functional.linear(h, mg.fc2.weight.to(self.device), mg.fc2.bias.to(self.device))

    @staticmethod
    def _window(m, H):
        """Additive mask for window sizes m [B] -> [B,H,K]: 0 for j<m, -1e10 else."""
        j = torch.arange(K, device=m.device)[None]
        return torch.where(j < m[:, None], 0.0, -1e10)[:, None, :].expand(-1, H, -1)

    def _exact_table(self):
        """Exact per-context head outputs for every own-event subset and every mask window:
        table [C, 2^K, K+1, H, hd] (all orders of the within-context packets)."""
        L, dev = self.layers[0], self.device
        H, hd = L["H"], L["hd"]
        ctx, code, kept = self._subset_variants(self.mode == "delete")
        nodes, evs, dts, _ = self._compact(ctx, kept)
        srcs = np.asarray([self.ctx_own[c]["src"] for c in range(self.C)])
        table = torch.zeros(self.C, 1 << K, K + 1, H, hd, device=dev)
        wins = torch.arange(K + 1, device=dev)
        for s in range(0, len(ctx), 1024):
            sl = slice(s, s + 1024)
            V = len(ctx[sl])
            q_in = torch.cat([self.x[torch.as_tensor(srcs[ctx[sl]], device=dev)], self._tenc(torch.zeros(V, device=dev))], 1)
            k_in = torch.cat([self.x[torch.as_tensor(nodes[sl], device=dev)],
                              self.edge_feat[torch.as_tensor(evs[sl], device=dev)],
                              self._tenc(torch.as_tensor(dts[sl], device=dev))], 2)
            qm, km = q_in.repeat_interleave(K + 1, 0), k_in.repeat_interleave(K + 1, 0)
            heads = self._heads(L, qm, km, self._window(wins.repeat(V), H)).view(V, K + 1, H, hd)
            table[torch.as_tensor(ctx[sl], device=dev), torch.as_tensor(code[sl], device=dev)] = heads
        self.partial_calls += len(ctx) * (K + 1)
        self.pow2 = (2.0 ** torch.arange(K, device=dev)).float()
        return table

    def _precompute_lower(self):
        dev = self.device
        self.table = None
        if getattr(self, "exact", False):
            self.table = self._exact_table()
            self.base_heads, self.delta, self.delta2, self.alt = None, None, None, None
            self.ctx_src = self.x[torch.as_tensor([o["src"] for o in self.ctx_own], device=dev)]
            self.valid_own = (self.own_idx >= 0).float()
            self._triu_t = torch.triu(torch.ones(K, K, dtype=torch.bool, device=dev), 1)
            return
        self.base_heads, self.delta, self.delta2 = self._lower_expansion(self.mode == "delete")
        self.ctx_src = self.x[torch.as_tensor([o["src"] for o in self.ctx_own], device=dev)]
        self.valid_own = (self.own_idx >= 0).float()
        self._triu_t = torch.triu(torch.ones(K, K, dtype=torch.bool, device=dev), 1)
        # bidirectional: a second expansion around the complement state (all own events deleted in
        # delete mode, all kept in keep mode) for rows that flip more than half a context's own events
        self.alt = self._lower_expansion(self.mode != "delete") if self.bidir else None

    def _lower_expansion(self, base_all_kept):
        """(base_heads [C,K+1,H,hd], delta [C,K+1,K,H,hd], delta2 or None) of per-context head outputs,
        for every mask window, expanded around a base own-event state (all kept / none kept)."""
        L = self.layers[0]
        H, hd, dev = L["H"], L["hd"], self.device
        variants = []
        for c, own in enumerate(self.ctx_own):
            n = len(own["events"])
            base = np.ones(n, bool) if base_all_kept else np.zeros(n, bool)
            variants.append((c, base.copy()))
            for j in range(n):
                v = base.copy()
                v[j] = ~v[j]
                variants.append((c, v))
            if self.order >= 2:
                for j in range(n):
                    for k2 in range(j + 1, n):
                        v = base.copy(); v[j] = ~v[j]; v[k2] = ~v[k2]
                        variants.append((c, v))
        nodes, evs, dts, srcs = [], [], [], []
        for c, kl in variants:
            own = self.ctx_own[c]
            sel = np.flatnonzero(kl)
            a = np.zeros(K, np.int64); b = np.zeros(K, np.int64); d = np.full(K, own["pad_dt"], np.float32)
            a[:len(sel)] = own["nodes"][sel]; b[:len(sel)] = own["events"][sel]; d[:len(sel)] = own["dt"][sel]
            nodes.append(a); evs.append(b); dts.append(d); srcs.append(own["src"])
        nodes = torch.as_tensor(np.stack(nodes), device=dev)
        evs = torch.as_tensor(np.stack(evs), device=dev)
        dts = torch.as_tensor(np.stack(dts), device=dev)
        srcs = torch.as_tensor(np.asarray(srcs), device=dev)
        V = len(variants)
        q_in = torch.cat([self.x[srcs], self._tenc(torch.zeros(V, device=dev))], 1)
        k_in = torch.cat([self.x[nodes], self.edge_feat[evs], self._tenc(dts)], 2)
        # all 11 mask windows per variant
        qm = q_in.repeat_interleave(K + 1, 0)
        km = k_in.repeat_interleave(K + 1, 0)
        wins = torch.arange(K + 1, device=dev).repeat(V)
        heads = self._heads(L, qm, km, self._window(wins, H)).view(V, K + 1, H, hd)
        self.partial_calls += V * (K + 1)
        base_heads = torch.zeros(self.C, K + 1, H, hd, device=dev)
        delta = torch.zeros(self.C, K + 1, K, H, hd, device=dev)
        delta2 = torch.zeros(self.C, K + 1, K, K, H, hd, device=dev) if self.order >= 2 else None
        i = 0
        for c, own in enumerate(self.ctx_own):
            st, n = i, len(own["events"])
            base_heads[c] = heads[i]
            for j in range(n):
                delta[c, :, j] = heads[i + 1 + j] - heads[i]
            i += 1 + n
            if self.order >= 2:
                for j in range(n):
                    for k2 in range(j + 1, n):
                        # second-order within-context interaction, for every mask window
                        delta2[c, :, j, k2] = heads[i] - heads[st + 1 + j] - heads[st + 1 + k2] + heads[st]
                        i += 1
        return base_heads, delta, delta2

    def _precompute_top(self, rn, re, rt):
        dev = self.device
        self.top_dt = torch.zeros(3, K + 1, device=dev)
        self.top_e = torch.zeros(3, K + 1, dtype=torch.long, device=dev)
        for r in range(3):
            for s in range(K):
                if self.slot_ctx[r, s] >= 0:
                    self.top_dt[r, s] = float(np.float32(np.float64(self.t) - np.float64(rt[r][s])))
                    self.top_e[r, s] = int(re[r][s])
            self.top_dt[r, K] = float(np.float32(np.float64(self.t) - 0.0))
        self.slot_ctx_t = torch.as_tensor(np.where(self.slot_ctx >= 0, self.slot_ctx, self.pad_ctx), device=dev)
        self.slot_valid = torch.as_tensor(self.slot_ctx >= 0, device=dev)
        self.slot_event_t = torch.as_tensor(np.where(self.slot_event >= 0, self.slot_event, 0), device=dev)
        self.roots = torch.as_tensor([int(self.target[0]), int(self.target[1]), 0], device=dev)
        self.top_enc = self._tenc(self.top_dt)                        # [3, K+1, D]
        self.zero_enc = self._tenc(torch.zeros(1))                    # [1, D]

    @torch.no_grad()
    def predict(self, flips):
        flips = flips.to(self.device)
        return self.predict_local(self._flip_local(flips, self.own_idx), self.kept_of(flips))

    def _xroot(self, r):
        # per-target constant; cached on device so the scorer needs no host->device copy
        # (required for CUDA-graph capture; values are identical)
        if not hasattr(self, "_xroot_cache"):
            self._xroot_cache = [self.x[self.roots[i]] for i in range(3)]
        return self._xroot_cache[r]

    @torch.no_grad()
    def predict_local(self, loc, kept):
        """Route-level entry (see TGATPackets.predict_local)."""
        B = loc.shape[0]
        self.surrogate_calls += B
        L0, L1 = self.layers
        H, hd, dev = L0["H"], L0["hd"], self.device
        # top-layer compaction per root row -> lower rows (3*K) contexts
        ctx_rows, dt_rows, e_rows, present_rows = [], [], [], []
        for r in range(3):
            sk = self.slot_valid[r][None] & kept[:, self.slot_event_t[r]]
            order = torch.argsort((~sk).float() * 100 + torch.arange(K, device=dev)[None].float(), dim=1)
            present = torch.gather(sk, 1, order)
            ctx_rows.append(torch.where(present, self.slot_ctx_t[r][order], torch.full_like(order, self.pad_ctx)))
            dt_rows.append(torch.where(present, order, torch.full_like(order, K)))   # slot index for encodings
            e_rows.append(torch.where(present, self.top_e[r][order], torch.zeros_like(order)))
            present_rows.append(present)
        ctx = torch.cat(ctx_rows, 1)                                   # [B, 30]
        own_flip = torch.gather(loc, 1, ctx[..., None].expand(-1, -1, K))   # [B,30,K]
        n_valid_ctx = self.n_own[None] - loc.sum(-1).long() if self.mode == "delete" else loc.sum(-1).long()
        n_valid = torch.gather(n_valid_ctx, 1, ctx)                    # [B,30]
        R = 3 * K
        b_idx = torch.arange(R, device=dev)
        partner = torch.stack([(2 * b_idx + h) % R for h in range(H)], 1)          # [30,H]
        m = n_valid[:, partner]                                         # [B,30,H]
        if self.table is not None:
            # exact: head h of row r reads its own context's subset entry under its partner row's mask window
            code = (own_flip * self.pow2).sum(-1).long()                # [B,30]
            heads = self.table[ctx[..., None].expand(-1, -1, H), code[..., None].expand(-1, -1, H), m,
                               torch.arange(H, device=dev)[None, None]]          # [B,30,H,hd]
            return self._top(heads, B, R, H, hd, e_rows, dt_rows, present_rows, ctx)
        # gather cached head outputs for (context, window) per head, then superpose own flips
        base = self.base_heads[ctx[..., None].expand(-1, -1, H), m, torch.arange(H, device=dev)[None, None]]  # [B,30,H,hd]
        if getattr(self, "fast", False):
            # head-matched gather only (the cross-head blocks were discarded anyway)
            dl = torch.stack([self.delta[ctx, m[..., h], :, h] for h in range(H)], 2)   # [B,30,H,K,hd]
        else:
            dl = self.delta[ctx[..., None].expand(-1, -1, H), m]           # [B,30,H,K,H',hd]
            dl = torch.stack([dl[:, :, h, :, h] for h in range(H)], 2)       # [B,30,H,K,hd]
        heads = base + torch.einsum("brk,brhkd->brhd", own_flip, dl)
        if self.delta2 is not None and getattr(self, "fast_dense2", False):
            # dense second-order term in row sub-chunks (rows with < 2 own flips contribute exactly 0),
            # no nonzero()/host sync and no per-pair Python loop
            for s0 in range(0, B, 256):
                f = own_flip[s0:s0 + 256]                              # [b,30,K]
                for h in range(H):
                    d2 = self.delta2[ctx[s0:s0 + 256], m[s0:s0 + 256, :, h], :, :, h, :]   # [b,30,K,K,hd]
                    heads[s0:s0 + 256, :, h] += torch.einsum("brj,brk,brjkd->brd", f, f, d2)
                    del d2
        elif self.delta2 is not None and getattr(self, "fast_pairs", False):
            # second-order term over the flipped own-event pairs only (delta2 is upper-triangular,
            # so this is the same sum as the block einsum below, up to fp summation order)
            bi, ri = torch.nonzero(own_flip.sum(-1) >= 2, as_tuple=True)
            if len(bi):
                f = own_flip[bi, ri] > 0.5                                         # [P,K]
                pm = f[:, :, None] & f[:, None, :] & self._triu                     # [P,K,K]
                p_, j_, k_ = torch.nonzero(pm, as_tuple=True)
                cc = ctx[bi, ri][p_]
                for h in range(H):
                    d2 = self.delta2[cc, m[bi, ri, h][p_], j_, k_, h]               # [Q,hd]
                    acc = torch.zeros(len(bi), hd, device=dev, dtype=heads.dtype).index_add_(0, p_, d2)
                    heads[bi, ri, h] += acc
        elif self.delta2 is not None:
            # sparse second-order term: only (set,row) pairs flipping >=2 own events
            bi, ri = torch.nonzero(own_flip.sum(-1) >= 2, as_tuple=True)
            for s0 in range(0, len(bi), 1024):              # chunked: bounded GPU memory
                b_, r_ = bi[s0:s0 + 1024], ri[s0:s0 + 1024]
                f = own_flip[b_, r_]                                   # [P,K]
                cc = ctx[b_, r_]
                for h in range(H):
                    d2 = self.delta2[cc, m[b_, r_, h], :, :, h, :]     # [P,K,K,hd], P<=1024
                    heads[b_, r_, h] += torch.einsum("pj,pk,pjkd->pd", f, f, d2)
                    del d2
        if self.alt is not None:
            nf, no = own_flip.sum(-1), self.n_own[ctx].float()                      # [B,30]
            if getattr(self, "bidir_zone", "half") == "exact" and self.mode == "delete":
                # delete mode: the complement is the empty neighbourhood, a singular state of the attention, so
                # its expansion is used only where it is exact (<= 2 flips from it); keep mode: the complement is
                # the full neighbourhood (regular), used for contexts more than half kept
                ua = (no - nf <= 2) & (nf > 2)
            else:
                ua = nf > 0.5 * no
            bi, ri = torch.nonzero(ua, as_tuple=True)
            if len(bi):
                ab, ad, ad2 = self.alt
                cc = ctx[bi, ri]
                fa = self.valid_own[cc] - own_flip[bi, ri]        # [P,K] flips relative to the complement state
                mm = m[bi, ri]                                     # [P,H]
                fb = fa > 0.5
                p_, j_, k_ = torch.nonzero(fb[:, :, None] & fb[:, None, :] & self._triu_t, as_tuple=True)
                hs = []
                for h in range(H):
                    hh = ab[cc, mm[:, h], h] + torch.einsum("pk,pkd->pd", fa, ad[cc, mm[:, h], :, h])
                    if ad2 is not None and len(p_):
                        hh = hh.index_add(0, p_, ad2[cc[p_], mm[p_, h], j_, k_, h])
                    hs.append(hh)
                heads[bi, ri] = torch.stack(hs, 1)
        return self._top(heads, B, R, H, hd, e_rows, dt_rows, present_rows, ctx)

    def _top(self, heads, B, R, H, hd, e_rows, dt_rows, present_rows, ctx):
        """Exact remaining computation from the lower-layer head outputs [B,30,H,hd]: fc/merger, the top layer
        with native mask coupling, and the decoder."""
        L0, L1 = self.layers
        dev = self.device
        h1 = self._finish(L0, heads.reshape(B * R, H, hd), self.ctx_src[ctx].reshape(B * R, -1)).view(B, R, -1)
        # top layer: rows src, dst, neg; head h of row r uses mask of row (2r+h) mod 3
        n_top = torch.stack([p.sum(1) for p in present_rows], 1)       # [B,3]
        outs = []
        for r in range(3):
            seq = h1[:, r * K:(r + 1) * K]
            k_in = torch.cat([seq, self.edge_feat[e_rows[r]], self.top_enc[r][dt_rows[r]]], 2)
            q_in = torch.cat([self._xroot(r).expand(B, -1), self.zero_enc.expand(B, -1)], 1)
            mt = torch.stack([n_top[:, (2 * r + h) % 3] for h in range(L1["H"])], 1)     # [B,H]
            j = torch.arange(K, device=dev)[None, None]
            add = torch.where(j < mt[..., None], 0.0, -1e10)
            hd_out = self._heads(L1, q_in, k_in, add)
            outs.append(self._finish(L1, hd_out, self._xroot(r).expand(B, -1)))
            if r == 1:
                break        # neg row only feeds masks; its embedding is not scored
        aff = self.model.affinity_score
        x = torch.cat([outs[0], outs[1]], 1)
        w1, b1, w2, b2 = (p.detach().to(dev) for p in (aff.fc1.weight, aff.fc1.bias, aff.fc2.weight, aff.fc2.bias))
        return (torch.relu(x @ w1.T + b1) @ w2.T + b2).view(-1)


def engine_for(model, case, mode, device="cuda", order=1, bidir=False, fast=False, fast_pairs=False, tgn_bidir=False,
               mobius=False, exact=False):
    """exact=True: tabulate every own-event subset of every lower context (all-order packets); the surrogate is
    then exact for any set (expansion order, bidir, Mobius and the TGN complement expansion are unused)."""
    if hasattr(model, "embedding_module"):
        eng = TGNPackets(model, case, mode, device, order=order, bidir=bool(tgn_bidir) and not exact, exact=exact)
        eng.bidir_zone = "exact" if tgn_bidir == 2 else "half"
        eng.fast = fast
        eng.fast_pairs = fast_pairs
        eng._triu = torch.triu(torch.ones(K, K, dtype=torch.bool, device=eng.device), 1)
        return eng
    eng = TGATPackets(model, case, mode, device, order=order, bidir=bidir and not exact, exact=exact)
    eng.mobius = mobius        # TGAT only (pre-check: it hurts TGN, whose heads use coupled mask windows)
    return eng
