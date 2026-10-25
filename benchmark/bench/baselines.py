"""Run unchanged native baseline search functions on frozen plan cases.

Each method calls the per-target function of its official runner (QIEA-TGX
native repo or the pinned QIEA-TGX-Plus repo). The only adapter is the hop
table loader, which returns the plan's hop table (verified identical to the
native hop file for every native target). All model calls are recorded so
the returned explanation is recovered as an actually evaluated set.
"""
import contextlib
import io
import sys
import time
import types

import numpy as np
import torch

from . import host, paths

PLUS_CODES = paths.PLUS / "Xmethods/codes"
NATIVE_CODES = paths.NATIVE / "Xmethods/codes"

METHODS = ["qiea_native", "qiea", "qiea_plus", "ga", "greedy", "random", "pg", "tgnnex", "cody"]


def _functions_package(codes_dir):
    """Resolve `functions` (the search kernels) to one repo, in this process."""
    for k in [k for k in sys.modules if k == "functions" or k.startswith("functions.")]:
        del sys.modules[k]
    pkg = types.ModuleType("functions")
    pkg.__path__ = [str(codes_dir / "functions")]
    sys.modules["functions"] = pkg


def target_probability(kind, initial, fidelity):
    factual, existed = paths.TYPES[kind]
    if factual == existed:          # fac/existed, cf/nonexisted: prob goes up
        return initial + fidelity
    return initial - fidelity


def fidelity_of(kind, p_full, p_expl):
    """QIEA-TGX(+) fidelity; Y equals `existed` because targets are predicted correctly."""
    factual, existed = paths.TYPES[kind]
    if factual:
        return (p_expl - p_full) if existed else (p_full - p_expl)
    return (p_full - p_expl) if existed else (p_expl - p_full)


class Recorder:
    """Wrap model.get_prob; keep every probability call restricted to candidates."""

    def __init__(self, model, candidates):
        self.model, self.cand = model, set(candidates)
        self.native = model.get_prob
        self.calls, self.total = [], 0
        self.times, self.ordinals = [], []      # per recorded call: wall-clock and full-forward ordinal
        self.t0 = time.perf_counter()

    def __enter__(self):
        def recorded(*a, **kw):
            value = self.native(*a, **kw)
            self.total += 1
            kept = kw.get("edge_idx_preserve_list")
            if isinstance(kept, (list, np.ndarray)):
                kept = set(map(int, kept))
                if kept.issubset(self.cand):
                    v = float(np.ravel(value.detach().cpu().numpy())[0])
                    if kw.get("logit", False):   # T-GNNExplainer scores tree nodes with logits
                        v = float(1.0 / (1.0 + np.exp(-v)))
                    self.calls.append((tuple(sorted(kept)), v))
                    self.times.append(time.perf_counter() - self.t0)
                    self.ordinals.append(self.total)
            return value
        self.model.get_prob = recorded
        return self

    def __exit__(self, *exc):
        self.model.get_prob = self.native


def _capture_tgnnex_selection():
    """Expose which MCTS tree node the native EvaluatorMCTSTG selects.

    The native evaluator reconstructs each node's prediction from node.P and
    returns only (flag, fidelity, size); its reported probability need not equal
    any model output. We replay its exact selection rule (including that the
    decreasing branch never updates best_prob, i.e. it keeps the LAST node with
    a prediction below 1) to recover the returned node's coalition. The native
    return values are unchanged and are checked against the replayed rule.
    """
    from Xmethods.codes.tgnnexplainer.evaluation import metrics_tg2_cf as M
    holder = {}
    if getattr(M.EvaluatorMCTSTG, "_bench_wrapped", False):
        return M.EvaluatorMCTSTG._bench_holder
    original = M.EvaluatorMCTSTG._evaluate_one

    def wrapped(self, single_results, event_idx, ori_cfpred, factual, existed, sparsity=0.5):
        out = original(self, single_results, event_idx, ori_cfpred, factual, existed, sparsity)
        tree_nodes = single_results[0]
        ori_logit = self.explainer.tgnn_reward_wraper.original_scores
        up = (factual & existed) or ((factual == 0) & (existed == 0))
        best_prob, selected = (0, None) if up else (1, None)
        for idx, node in enumerate(tree_nodes):
            if factual:
                logit_pred = node.P + ori_logit if ori_logit >= 0 else ori_logit - node.P
            else:
                logit_pred = ori_logit - node.P if ori_logit >= 0 else ori_logit + node.P
            new_pred = 1 / (1 + np.exp(-logit_pred))
            if up:
                if best_prob < new_pred:
                    best_prob, selected = new_pred, idx
            elif new_pred < best_prob:
                selected = idx
        holder["coalition"] = sorted(map(int, tree_nodes[selected].coalition))
        holder["native_out"] = out
        holder["n_nodes"] = len(tree_nodes)
        return out

    M.EvaluatorMCTSTG._evaluate_one = wrapped
    M.EvaluatorMCTSTG._bench_wrapped = True
    M.EvaluatorMCTSTG._bench_holder = holder
    return holder


class BaselineRunner:
    def __init__(self, method, dataset, backbone, kind, phi, scratch, n_trials=500, plus_overrides=None,
                 device="cpu", time_budget=None):
        assert method in METHODS
        # time_budget: {"run_dir": DIR, "variant": NAME} -> per-case wall-clock budget =
        # that variant's recorded search_seconds on the same case; QIEA-TGX+ is restarted with
        # seeds seed+1, seed+2, ... until the budget is used (matched wall-clock comparator).
        self.budgets = None
        if time_budget is not None:
            assert method == "qiea_plus"
            setting = next(k for k, v in paths.SETTINGS.items() if tuple(v) == (dataset, backbone))
            self.budgets = self._load_budgets(dict(time_budget, setting=setting), kind, phi)
        self.method, self.dataset, self.backbone, self.kind, self.phi = method, dataset, backbone, kind, phi
        self.factual, self.existed = paths.TYPES[kind]
        # Search device only. Plans and the replay that produces every reported
        # number stay on CPU, so all methods are scored by the same arithmetic.
        self.device = device
        host.bootstrap()
        torch.set_num_threads(1)
        self.cfg_model, self.events, self.model = host.get_model(dataset, backbone, device)
        native_cfg = method == "qiea_native"
        explainer = "subgraphx_tg" if method == "tgnnex" else "pg_explainer_tg"
        cfg = host.compose_config(dataset, backbone, explainer, scratch=scratch,
                                  config_root=(paths.NATIVE / "Xmethods/config") if native_cfg else None,
                                  device=device)
        cfg.sparse_ratio, cfg.factual, cfg.existed, cfg.n_trials = float(phi), self.factual, self.existed, int(n_trials)
        if method == "qiea_plus":
            cfg.qiea_tgx_plus.enabled = True
            for k, v in (plus_overrides or {}).items():
                cfg.qiea_tgx_plus[k] = v
        elif "qiea_tgx_plus" in cfg:
            cfg.qiea_tgx_plus.enabled = False
        self.cfg = cfg
        codes = NATIVE_CODES if native_cfg else PLUS_CODES
        if method != "cody":
            _functions_package(codes)
            runner = {"qiea_native": "QIEA-TGX_run.py", "qiea": "QIEA-TGX_run.py", "qiea_plus": "QIEA-TGX_run.py",
                      "ga": "GA-TGX_run.py", "greedy": "GreeDy_run.py", "random": "random_run.py",
                      "pg": "PGEx_run.py", "tgnnex": "TGNNEx_run.py"}[method]
            with contextlib.redirect_stdout(io.StringIO()):
                self.module = host.native_module(codes / runner, f"runner_{method}")
        self.base_explainer = host.make_explainer(self.model, self.cfg_model, self.events, device=device)
        if method == "pg":
            e = self.base_explainer
            e.explainer_ckpt_path = e._ckpt_path(cfg.explainers.explainer_ckpt_dir, backbone, dataset, "pg_explainer_tg")
            assert e.explainer_ckpt_path.exists(), e.explainer_ckpt_path
        if method == "tgnnex":
            from Xmethods.codes.tgnnexplainer.method.other_baselines_tg import PGExplainerExt
            with contextlib.redirect_stdout(io.StringIO()):
                self.pg_model, _ = PGExplainerExt.expose_explainer_model(
                    self.model, model_name=backbone, explainer_name="pg_explainer_tg", dataset_name=dataset,
                    ckpt_dir=cfg.explainers.explainer_ckpt_dir, device=torch.device(device))

    @staticmethod
    def _load_budgets(tb, kind, phi):
        import json
        from pathlib import Path
        cell = Path(tb["run_dir"]) / "runs" / tb["variant"] / f"{tb['setting']}__{kind}__phi{float(phi)}"
        out = {}
        for f in sorted(cell.glob("shard*.jsonl")):
            for l in f.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    out[r["case_id"]] = float(r.get("search_seconds") or r["seconds"])
        assert out, cell
        return out

    def _patch_hops(self, hops):
        table = np.array(hops)
        if hasattr(self.module, "get_hops"):
            self.module.get_hops = lambda *a, **k: table
        if hasattr(self.module, "create_hops"):
            self.module.create_hops = lambda *a, **k: table

    def run_case(self, case):
        """Return the native explanation and accounting for one frozen case."""
        target = np.asarray(case["target"], dtype=float)
        lists = target[None]
        events = self.events.copy()
        cands = case["candidates"]
        if self.method != "cody":
            self._patch_hops(case["hops"])
        cfg, f, ex = self.cfg, self.factual, self.existed
        up_down = int(f == ex)
        began = time.perf_counter()
        log = io.StringIO()
        with Recorder(self.model, cands) as rec, torch.no_grad(), contextlib.redirect_stdout(log):
            if self.method in ("qiea_native", "qiea", "qiea_plus"):
                agents = int(cfg.QIEA_agents)
                budget = None if self.budgets is None else self.budgets[case["case_id"]]
                restarts, restart_starts = 0, []
                while True:
                    restart_starts.append(round(time.perf_counter() - began, 4))
                    # The official EA reseeds numpy with a constant inside explainer._initialize
                    # (np.random.seed(1)), so its seed argument never reaches the search RNG. For restarts
                    # k >= 1 every numpy reseed is offset by k so the restart is a genuinely different run;
                    # restart 0 is the unmodified native run. The search code itself is untouched.
                    orig_seed = np.random.seed
                    if restarts > 0:
                        np.random.seed = (lambda s=None, _o=orig_seed, _k=restarts:
                                          _o(None if s is None else (int(s) + 7919 * _k) % (2 ** 32)))
                    try:
                        result, n, p0, _, _ = self.module.EA(self.base_explainer, self.model, up_down, f, lists, events,
                                                             0, ex, cfg, 0, int(cfg.seed) + restarts,
                                                             [agents, int(cfg.n_trials / agents)], int(cfg.func_index))
                    finally:
                        np.random.seed = orig_seed
                    if restarts == 0:
                        fid, size = float(result[1]), int(result[2])   # native return of the first run
                    restarts += 1
                    if budget is None or time.perf_counter() - began >= budget:
                        break
            elif self.method == "ga":
                result, n, p0, _, _ = self.module.GA(self.base_explainer, self.model, up_down, f, lists, events, 0, ex,
                                                     cfg, 0, int(cfg.seed))
                fid, size = float(result[1]), int(result[2])
            elif self.method == "greedy":
                result, n, p0, _, _, _ = self.module.greedy_run(events, self.model, lists, 0, time.time(), f, ex,
                                                                float(cfg.sparse_ratio), cfg, self.base_explainer)
                fid, size = float(result[-1][1]), int(result[-1][2])
            elif self.method == "random":
                _, fid, size, n, _, p0, _ = self.module.random_run_sp(events, self.model, lists, 0, f, ex,
                                                                      float(cfg.sparse_ratio), cfg, self.base_explainer,
                                                                      int(cfg.n_trials))
                fid, size = float(fid), int(size)
            elif self.method == "pg":
                result, n, p0, _, _ = self.module.pg_run(events, self.model, lists, 0, f, ex, float(cfg.sparse_ratio),
                                                         cfg, self.base_explainer, time.time())
                fid, size = float(result[-1][1]), int(result[-1][2])
            elif self.method == "tgnnex":
                holder = _capture_tgnnex_selection()
                holder.clear()
                _, fid, size, n, _, p0, _, _, _ = self.module.one_process(cfg, None, lists, events, self.model,
                                                                         float(cfg.sparse_ratio), 0, f, ex, self.pg_model)
                fid, size = float(fid), int(size)
                tg_kept = tuple(holder["coalition"])
                assert (len(tg_kept) if f else n - len(tg_kept)) == size
            elif self.method == "cody":
                from . import cody_adapter
                deleted, n, p0 = cody_adapter.explain(self.model, self.events, case, self.kind, self.phi)
                kept = tuple(sorted(set(cands) - set(deleted)))
                fid, size = None, len(deleted)
        seconds = time.perf_counter() - began
        if torch.is_tensor(p0):
            p0 = p0.detach().cpu().numpy()
        p0 = float(np.ravel(p0)[0]) if not isinstance(p0, float) else p0
        assert n == len(cands), (n, len(cands))
        # 1e-5: CUDA float32 reduction order drifts ~1e-6 from the CPU plan value; every
        # fidelity is recomputed identically on CPU at replay
        assert abs(p0 - case["p_full"]) < 1e-5, (p0, case["p_full"])
        if self.method == "cody":
            explanation_kept = kept
        elif self.method == "tgnnex":
            explanation_kept = tg_kept   # native node; its true fidelity comes from replay
        else:
            p_final = target_probability(self.kind, p0, fid)
            want = (lambda k: len(k) == size) if f else (lambda k: len(cands) - len(k) == size)
            # closest evaluated set of the returned size (GPU batch composition perturbs p ~1e-6)
            matches = sorted((abs(p - p_final), i, k) for i, (k, p) in enumerate(rec.calls)
                             if want(k) and abs(p - p_final) < 1e-5)
            assert matches, (self.method, case["case_id"], "returned explanation was never evaluated")
            explanation_kept = matches[0][2]
        kept = list(explanation_kept)
        expl = kept if f else sorted(set(cands) - set(kept))
        # Best set the method itself evaluated within the floor cap (post-hoc
        # "best evaluated" variant; differs from the native return only when the
        # native selection is not best-so-far, e.g. T-GNNExplainer's evaluator).
        cap = case["floor_caps"][str(float(self.phi))]
        sign = 1.0 if f == ex else -1.0
        best = None
        for k, p in rec.calls:
            size_k = len(k) if f else len(cands) - len(k)
            if 1 <= size_k <= cap:
                if best is None or sign * p > sign * best[1]:
                    best = (k, p)
        best_kept = list(best[0]) if best else None

        def best_where(ok):
            b = None
            for i, (k, p) in enumerate(rec.calls):
                size_k = len(k) if f else len(cands) - len(k)
                if ok(i) and 1 <= size_k <= cap and (b is None or sign * p > sign * b[1]):
                    b = (k, p)
            return list(b[0]) if b else None
        # 500-full-forward truncation (the protocol budget, f(Gc) included in the ordinal count)
        best_500 = best_where(lambda i: rec.ordinals[i] <= 500)
        extra = {}
        if self.method in ("qiea_native", "qiea", "qiea_plus"):
            extra["restarts"] = restarts
        if self.budgets is not None:
            # matched wall-clock: best set evaluated before the budget elapsed (restarts included)
            t_rec0 = began - rec.t0
            extra.update({"budget_seconds": budget,
                          "kept_within_budget": best_where(lambda i: rec.times[i] - t_rec0 <= budget),
                          "forwards_within_budget": int(sum(1 for t in rec.times if t - t_rec0 <= budget))})
            # matched-wall-clock comparator: the better (by its own evaluated probability) of the native
            # first-run explanation and the best set evaluated before the budget elapsed (conservative:
            # never below native QIEA-TGX+, also when the budget ends before the first in-cap evaluation)
            extra["first_run_kept"] = kept
            wb = extra["kept_within_budget"]
            pk = {tuple(k): p for k, p in rec.calls}
            if wb is not None and sign * pk[tuple(wb)] > sign * pk.get(tuple(kept), -sign * np.inf):
                kept = wb
            extra["wc_source"] = "within_budget" if kept is wb else "first_run"
            # harness log (search untouched): restart start times and every improvement of the best in-cap
            # objective (seconds since search start, sign * probability), for exact shorter-budget reconstruction
            extra["restart_starts"] = restart_starts
            trace, bv = [], -np.inf
            for i, (k, p) in enumerate(rec.calls):
                size_k = len(k) if f else len(cands) - len(k)
                if 1 <= size_k <= cap and sign * p > bv:
                    bv = sign * p
                    trace.append([round(rec.times[i] - t_rec0, 4), round(float(bv), 7)])
            extra["improvement_trace"] = trace
            expl = kept if f else sorted(set(cands) - set(kept))
        return {"method": self.method, "case_id": case["case_id"], "explanation": expl,
                "explanation_size": len(expl), "kept": kept, "native_fidelity": fid,
                "best_evaluated_kept_within_floor_cap": best_kept,
                "best_evaluated_kept_within_floor_cap_first500": best_500, **extra,
                "full_forward_calls": rec.total, "candidate_calls": len(rec.calls),
                "seconds": seconds, "log_tail": log.getvalue()[-500:]}
