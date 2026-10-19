"""Paired selection-only experiment using the unchanged mechanism scorer."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qiea_native"))
from common import inputs, load, sha256, verify_copy, write_json
from engine import response_for
from search import Scores
from balanced_search import combination


def verify_lock(root):
    locked = json.loads((root / "lock.json").read_text())
    for path, digest in locked["source_and_plan_hashes"].items():
        assert sha256(path) == digest, path
    return locked


@torch.no_grad()
def select(model, case, limit, return_context=False):
    started = time.monotonic()
    response = response_for(model, case)
    n = len(response.events)
    response.base = response.lower(())
    f0 = response.native(())
    singleton_logits, deltas = [], []
    for event in response.events:
        singleton_logits.append(response.native([event]))
        deltas.append(response.lower([event])-response.base)
    response.deltas = torch.stack(deltas)
    singletons = np.asarray(singleton_logits)
    g0 = float(response.predict(np.zeros((1, n), dtype=bool))[0])
    gs = response.predict(np.eye(n, dtype=bool))
    identity = max(abs(g0-f0), float(np.max(np.abs(gs-singletons))))
    assert identity < 1e-5, identity
    correction = (singletons-f0)-(gs-g0)
    sign = 1 if f0 > 0 else -1

    def mechanism(masks):
        logits = response.predict(masks)+(f0-g0)+masks @ correction
        return sign*(f0-logits)

    # Control uses the exact same native singletons, with no interaction term.
    additive = lambda masks: masks @ (sign*(f0-singletons))
    mechanism_scores = Scores(n, mechanism, ceiling=limit)
    selected, search_audit = combination(mechanism_scores, case["qiea_budget"], width=4)
    old = tuple(search_audit["old_greedy"])
    additive_scores = Scores(n, additive, ceiling=limit)
    additive_selected, additive_audit = combination(additive_scores, case["qiea_budget"], width=4)
    methods = {}
    for name, ids, scores in (("mechanism_greedy", old, mechanism_scores),
                             ("mechanism_combination", selected, mechanism_scores),
                             ("additive_combination", additive_selected, additive_scores)):
        methods[name] = {"deleted": response.events[list(ids)].tolist(),
                         "predicted_logit": float(f0-sign*scores.values[ids]),
                         "predicted_directional_effect": scores.values[ids]}
    # Save full surrogate landscape searched, including alternatives that might
    # explain wrong rankings. It contains no native joint outcomes.
    landscape = [{"deleted": response.events[list(ids)].tolist(), "predicted_logit": float(f0-sign*score)}
                 for ids, score in mechanism_scores.values.items()]
    selection = {"methods": methods, "mechanism_search": search_audit, "additive_search": additive_audit,
            "singleton_logits": singleton_logits, "original_logit": f0,
            "identity_max_error": identity, "native_full_calls": response.native_full_calls,
            "native_first_layer_batch_calls": response.partial_calls,
            "first_layer_context_count": len(response.contexts),
            "surrogate_top_layer_instances": response.surrogate_calls,
            "selection_seconds": time.monotonic()-started}
    if return_context:
        return selection, landscape, response, mechanism_scores
    return selection, landscape

