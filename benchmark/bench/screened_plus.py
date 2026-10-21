"""Packet-screened QIEA-TGX+ dynamics (phase "P" of CGS).

Replicates the QIEA-TGX+ search loop (functions/QIEAplus_func.py, pinned 9fc1e74):
two agents (Large/Small rotation scales), ARGO adaptive rotation, interval-based
information exchange with deferral, two-stage stagnation early stopping and the
post-optimisation of undetermined qubits. The only change is the observation
step: instead of evaluating ONE observation natively, M observations are drawn
from the agent's qubits with the hop-aware observation operator and the one with
the best (corrected) packet-surrogate prediction is evaluated natively. Qubits
start from the packet-Banzhaf prior. With scorer="additive" the screen and the
prior use additive single-event effects instead (matched ablation).

Native evaluations are counted by OursRunner.native and capped by the caller.
"""
import numpy as np

PLUS_DEFAULTS = {
    "p_evals": 400,          # native evaluations available to this phase (incl. post-optimisation)
    "p_screen": 256,
    "p_theta_s": (0.001, 0.01),
    "p_theta_l": (0.1, 0.5),
    "p_K": 1.0,
    "p_exchange": 10,
    "p_max_ext": 50,
    "p_n1": 80,
    "p_n2": 150,
    "p_tau": (0.1, 0.9),
    "p_iterations": 250,
}


def run_phase_p(runner, case, N, cap, rng):
    """runner: OursRunner (provides _observe, _ghat, _nobj, native, _refit, _banzhaf_prior)."""
    p = dict(PLUS_DEFAULTS, **{k: v for k, v in runner.p.items() if k.startswith("p_")})
    runner.hop = runner._hop_structure(case, N)
    delete = runner.mode == "delete"
    b = runner._banzhaf_prior(cap, rng)
    z = (b - b.mean()) / (b.std() + 1e-9)
    pflip = np.clip(0.5 + runner.p["s_prior_lambda"] * z, 0.1, 0.9)
    keep0 = (1 - pflip) if delete else pflip
    H = runner.p["s_hgate"]
    lo, hi = np.arccos(np.sqrt(1 - H)), np.arccos(np.sqrt(H))
    Q = [np.arcsin(np.sqrt(keep0)).copy(), np.arcsin(np.sqrt(keep0)).copy()]   # 0 = Large, 1 = Small
    limit = runner.native.calls + p["p_evals"]

    def genome(x):                 # QIEA genome = kept indicator
        return (~x if delete else x).astype(float)

    def prob(v):                   # objective (sign*logit) -> signed probability fitness
        return 1.0 / (1.0 + np.exp(-v))

    def observe(i):
        kp = np.sin(Q[i]) ** 2
        pf = (1 - kp) if delete else kp
        for _ in range(20):
            X = runner._observe(pf, cap, p["p_screen"], rng, *(runner._draw_caps(cap, rng) if p["p_screen"] == runner.p["s_screen"] else (None, None)))
            X = X[X.sum(1) >= 1]
            X = X[[not runner.native.seen(x) for x in X]]
            if len(X):
                from .ours import _unique
                X = _unique(X)
                return X[int(np.argmax(runner._ghat(X)))]
        return None

    best_a = [None, None]           # agent best genome (flip vector) and fitness
    fit_a = [-np.inf, -np.inf]
    gbest = [(None, -np.inf), (None, -np.inf)]   # Large / Small global bests
    # initial observation per agent (QIEA-TGX+ evaluates each once)
    for i in range(2):
        if runner.native.calls >= limit:
            return
        x = observe(i)
        if x is None:
            return
        f = prob(runner._nobj(x))
        best_a[i], fit_a[i] = x.copy(), f
        if f > gbest[i][1]:
            gbest[i] = (x.copy(), f)
    best_of_both = max(gbest[0][1], gbest[1][1])
    prev_best, stagnation, large_active = best_of_both, 0, True
    since_sync, next_check, prev_sync = 0, p["p_exchange"], best_of_both
    for it in range(p["p_iterations"]):
        cur = [None, None]
        for i in range(2):
            if i == 0 and not large_active:
                continue
            if runner.native.calls >= limit - 1:
                break
            x = observe(i)
            if x is None:
                continue
            f = prob(runner._nobj(x))
            cur[i] = (x, f)
            tmin, tmax = (p["p_theta_l"] if i == 0 else p["p_theta_s"])
            step = (tmin + min(abs(f - fit_a[i]) / p["p_K"], 1.0) * (tmax - tmin)) * np.pi
            if f < fit_a[i]:                                          # worse than agent best: rotate toward it
                Q[i] = np.clip(Q[i] + (genome(best_a[i]) - genome(x)) * step, lo, hi)
        for i in range(2):
            if cur[i] is None:
                continue
            x, f = cur[i]
            if f > fit_a[i]:
                best_a[i], fit_a[i] = x.copy(), f
            if f > gbest[i][1]:
                gbest[i] = (x.copy(), f)
        if runner.native.calls % 25 == 0:
            runner._refit()
        since_sync += 1
        if since_sync == next_check and large_active:
            cur_best = max(gbest[0][1], gbest[1][1])
            if cur_best > prev_sync or (next_check - p["p_exchange"]) >= p["p_max_ext"]:
                w = 0 if gbest[0][1] > gbest[1][1] else 1
                l = 1 - w
                gbest[l] = (gbest[w][0].copy(), gbest[w][1])
                Q[l] = Q[w].copy()
                best_a[l], fit_a[l] = gbest[w][0].copy(), gbest[w][1]
                prev_sync, since_sync, next_check = cur_best, 0, p["p_exchange"]
            else:
                next_check += p["p_exchange"]
        best_of_both = max(gbest[0][1], gbest[1][1]) if large_active else gbest[1][1]
        if best_of_both > prev_best:
            prev_best, stagnation = best_of_both, 0
        else:
            stagnation += 1
        if stagnation >= p["p_n1"] and large_active:
            large_active = False
        if stagnation >= p["p_n2"] or runner.native.calls >= limit - 1:
            break
    # post-optimisation of undetermined qubits of the winning scale
    w = 0 if gbest[0][1] > gbest[1][1] else 1
    xbest, fbest = gbest[w]
    if xbest is None:
        return
    beta2 = np.sin(Q[w]) ** 2
    U = np.flatnonzero((beta2 > p["p_tau"][0]) & (beta2 < p["p_tau"][1]))
    hop_rank = np.zeros(N, int)
    hop_rank[runner.hop[1]] = 1              # 1-hop first (ascending hops), as the native sort
    U = U[np.argsort(hop_rank[U], kind="stable")]
    g = genome(xbest) > 0.5                 # kept indicator
    used = U[g[U]]                          # deletion candidates: currently in the explanation graph
    unused = U[~g[U]]
    x = xbest.copy()
    for j in list(used) + list(unused):
        if runner.native.calls >= limit:
            break
        y = x.copy()
        y[j] = ~y[j]
        y = runner._canon(y[None])[0]          # no-op flips cleared (identity when canon is off)
        if not (1 <= y.sum() <= cap) or runner.native.seen(y):
            continue
        f = prob(runner._nobj(y))
        if f > fbest:
            x, fbest = y, f
    runner._refit()
