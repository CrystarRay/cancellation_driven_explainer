"""Paired query-level statistics used for every comparison."""
import numpy as np

TIE = 1e-6


def paired(a, b, n_boot=10000, seed=0):
    """Mean of a-b, percentile bootstrap 95% CI over queries, and W/T/L."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "ci95": [float(lo), float(hi)],
            "win": int((d > TIE).sum()), "tie": int((np.abs(d) <= TIE).sum()), "loss": int((d < -TIE).sum()),
            "ci_excludes_zero_positive": bool(lo > 0)}


def describe(x):
    x = np.asarray(x, float)
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0}
