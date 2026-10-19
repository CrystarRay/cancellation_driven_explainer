"""Deterministic cardinality beam with pair additions and single swaps."""
from itertools import combinations

import numpy as np


class Scores:
    def __init__(self, n, scorer, ceiling=50000):
        self.n, self.scorer, self.ceiling = n, scorer, ceiling
        self.values = {}
        self.truncated = False

    def evaluate(self, sets):
        sets = sorted(set(tuple(sorted(s)) for s in sets))
        assert all(len(s) == len(set(s)) and all(0 <= i < self.n for i in s) for s in sets)
        missing = [s for s in sets if s not in self.values]
        room = self.ceiling-len(self.values)
        if len(missing) > room:
            self.truncated = True
            missing = missing[:room]
        for start in range(0, len(missing), 128):
            part = missing[start:start+128]
            masks = np.zeros((len(part), self.n), dtype=bool)
            for row, s in enumerate(part):
                masks[row, list(s)] = True
            values = np.asarray(self.scorer(masks), dtype=float)
            assert values.shape == (len(part),) and np.isfinite(values).all()
            self.values.update(zip(part, map(float, values)))
        return [s for s in sets if s in self.values]

    def top(self, sets, width):
        return sorted(sets, key=lambda s: (-self.values[s], len(s), s))[:width]


def greedy(scores, budget):
    selected = ()
    path = [selected]
    scores.evaluate(path)
    for _ in range(budget):
        candidates = [tuple(sorted((*selected, i))) for i in range(scores.n) if i not in selected]
        candidates = scores.evaluate(candidates)
        if not candidates:
            break
        selected = scores.top(candidates, 1)[0]
        path.append(selected)
    best = sorted(enumerate(path), key=lambda x: (-scores.values[x[1]], x[0]))[0][1]
    return best, path


def combination(scores, budget, width=4):
    if not 0 <= budget <= scores.n:
        raise ValueError("Invalid deletion budget")
    old_best, greedy_path = greedy(scores, budget)
    beams = {0: [()]}
    trace = []
    for size in range(1, budget+1):
        proposed = {s for s in greedy_path if len(s) == size}
        for previous_size, count in ((size-1, 1), (size-2, 2)):
            for previous in beams.get(previous_size, []):
                remaining = [i for i in range(scores.n) if i not in previous]
                proposed.update(tuple(sorted((*previous, *added))) for added in combinations(remaining, count))
        available = scores.evaluate(proposed)
        if not available:
            break
        beam = scores.top(available, width)
        swaps = set(beam)
        for state in beam:
            remaining = [i for i in range(scores.n) if i not in state]
            for dropped in state:
                swaps.update(tuple(sorted((*[i for i in state if i != dropped], added))) for added in remaining)
        available_swaps = scores.evaluate(swaps)
        beams[size] = scores.top(set(beam) | set(available_swaps), width)
        trace.append({"size": size, "add_proposals": len(proposed), "swap_proposals": len(swaps),
                      "beam": [list(s) for s in beams[size]], "unique_scored": len(scores.values)})
        if scores.truncated:
            break
    best = scores.top([s for s in scores.values if len(s) <= budget], 1)[0]
    assert scores.values[best] >= scores.values[old_best]
    return best, {"old_greedy": list(old_best), "greedy_path": [list(s) for s in greedy_path],
                  "unique_scored": len(scores.values), "score_limit_reached": scores.truncated,
                  "predicted_effect": scores.values[best], "trace": trace}
