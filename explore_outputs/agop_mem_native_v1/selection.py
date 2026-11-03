"""Original MemExplainer objective, plus an independent AGOP selector."""
import itertools
import numpy as np


def kl_from_logits(reference, selected):
    p = np.exp(-np.logaddexp(0., -reference))
    return np.maximum(0., np.logaddexp(0., selected)-np.logaddexp(0., reference)-p*(selected-reference))


def native_select(events, contributions, original, k):
    """Exact cardinality subset optimizer for the official scalar KL objective.

    KL is decreasing below the reference logit and increasing above it. For
    each right-hand partial subset, find the nearest disjoint left subset on
    each side. Enumerating right subsets covers every complete subset.
    """
    events = np.asarray(events, dtype=np.int64)
    c = np.asarray(contributions, dtype=np.float64)
    k = min(k, len(c))
    if k == 0:
        return [], float(kl_from_logits(original,0.))
    if k == 1:
        values = kl_from_logits(original, c)
        best = int(np.argmin(values))
        return [int(events[best])], float(values[best])
    low = np.argsort(c, kind='stable')[:k]
    high = np.argsort(-c, kind='stable')[:k]
    if c[high].sum() <= original:
        return sorted(events[high].tolist()), float(kl_from_logits(original, c[high].sum()))
    if c[low].sum() >= original:
        return sorted(events[low].tolist()), float(kl_from_logits(original, c[low].sum()))
    if k == 2:
        pairs = np.array(list(itertools.combinations(range(len(c)), 2)), dtype=np.int32)
        values = kl_from_logits(original, c[pairs].sum(axis=1))
        j = int(np.argmin(values))
        return sorted(events[pairs[j]].tolist()), float(values[j])
    left = np.array(list(itertools.combinations(range(len(c)), 2)), dtype=np.int32)
    sums = c[left].sum(axis=1)
    order = np.argsort(sums, kind='stable')
    left, sums = left[order], sums[order]
    best = (float('inf'), ())
    rights = itertools.combinations(range(len(c)), k-2)
    while True:
        chunk = list(itertools.islice(rights, 100000))
        if not chunk:
            break
        right = np.array(chunk, dtype=np.int32)
        right_sums = c[right].sum(axis=1)
        insertion = np.searchsorted(sums, original-right_sums)
        for direction, initial in [(-1,insertion-1),(1,insertion)]:
            index = initial.copy()
            valid = (index>=0)&(index<len(sums))
            unresolved = valid.copy()
            while unresolved.any():
                rows = np.flatnonzero(unresolved)
                overlap = (left[index[rows],:,None] == right[rows,None,:]).any(axis=(1,2))
                unresolved[rows[~overlap]] = False
                bad = rows[overlap]
                index[bad] += direction
                invalid = bad[(index[bad]<0)|(index[bad]>=len(sums))]
                valid[invalid] = False
                unresolved[invalid] = False
            rows = np.flatnonzero(valid)
            if not len(rows):
                continue
            values = kl_from_logits(original, right_sums[rows]+sums[index[rows]])
            j = int(np.argmin(values))
            row = rows[j]
            kept = tuple(sorted(events[np.r_[right[row],left[index[row]]]].tolist()))
            trial = (float(values[j]), kept)
            if trial < best:
                best = trial
    assert len(best[1]) == k
    return list(best[1]), best[0]


def beam_select(events, responses, offset, budgets=(1,2,3,4,5), width=128):
    """Minimize average squared approximate logit error of removed events."""
    n = len(events)
    if n == 0:
        return {str(k):{'events':[],'score':float(offset**2)} for k in budgets}
    base = offset + responses.sum(axis=1)
    beam = [()]
    selections = {}
    for k in range(1, min(max(budgets),n)+1):
        proposals = sorted({tuple(sorted(old+(j,))) for old in beam for j in range(n) if j not in old})
        subsets = np.asarray(proposals, dtype=np.int64)
        error = base[:,None]-responses[:,subsets].sum(axis=2)
        values = np.mean(error**2, axis=0)
        order = np.argsort(values, kind='stable')[:width]
        beam = [proposals[j] for j in order]
        selections[k] = {'events':[int(events[j]) for j in beam[0]],'score':float(values[order[0]])}
    return {str(k): selections[min(k,n)] for k in budgets}


def qualify_selection():
    rng = np.random.default_rng(184)
    checks = []
    for trial in range(4):
        c = rng.normal(size=12)
        target = float(rng.normal())
        for k in range(1,6):
            selected, score = native_select(list(range(1,13)),c,target,k)
            brute = min(float(kl_from_logits(target,c[list(ids)].sum())) for ids in itertools.combinations(range(12),k))
            assert abs(score-brute)<1e-12,(trial,k,score,brute)
            checks.append({'trial':trial,'k':k,'objective_error':abs(score-brute)})
    return checks
