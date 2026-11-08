"""Frozen, small native replay sweep; mathematical semantics in PROTOCOL.md."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'agop_event_gate_prelogit_v1'
spec = importlib.util.spec_from_file_location('gate_v1', OLD / 'run.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
SEED = 2026110401
METHODS = ['memory_pair', 'embedding_pair', 'preactivation', 'prelogit',
           'unit_prelogit', 'standardized_prelogit', 'head_components', 'logit',
           'probability', 'hellinger', 'fisher_logit', 'head_mix']
KEYS = ['memory_pair', 'embedding_pair', 'preactivation', 'prelogit', 'logit', 'probability']


def save(name, value):
    path = HERE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read(name):
    return json.loads((HERE / name).read_text())


def lock_files(paths):
    return {'files': {str(p): g.sha(p) for p in paths}}


def verify():
    g.verify(read('SOURCE_LOCK.json'))


def cases(split):
    return [c for c in read('CASES.json')['cases'] if c['split'] == split]


def capture(host, case, memory):
    head = host.model.affinity_score
    cache = {}
    def grab_input(module, inputs):
        cache['embedding_pair'] = torch.cat(inputs, dim=-1).detach().numpy().reshape(-1)
    def grab_pre(module, inputs, result):
        cache['preactivation'] = result.detach().numpy().reshape(-1)
    def grab_post(module, inputs, result):
        cache['prelogit'] = result.detach().numpy().reshape(-1)
    handles = [head.register_forward_pre_hook(grab_input), head.fc1.register_forward_hook(grab_pre),
               head.act.register_forward_hook(grab_post)]
    try:
        z = float(host.logit(case, memory))
    finally:
        for handle in handles:
            handle.remove()
    cache['memory_pair'] = memory[[case['source'], case['destination']]].detach().numpy().reshape(-1)
    cache['logit'] = np.array([z])
    cache['probability'] = np.array([g.probability(z)])
    assert all(np.isfinite(v).all() for v in cache.values())
    assert [len(cache[k]) for k in KEYS] == [344, 344, 172, 172, 1, 1]
    return cache


def replay(host, case, mask):
    events = g.kept(mask, case['events'])
    memory = host.replay_selected(events, native=True)
    with host.selected_neighbors(events):
        return capture(host, case, memory)


def transform(raw, method, w, scale):
    r, z, p = raw['prelogit'], raw['logit'], raw['probability']
    if method in KEYS:
        return raw[method]
    if method == 'unit_prelogit':
        return r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12)
    if method == 'standardized_prelogit':
        return r / scale
    if method == 'head_components':
        return r * w
    if method == 'hellinger':
        return 2*np.sqrt(np.concatenate([p, 1-p], axis=-1))
    if method == 'fisher_logit':
        return z
    if method == 'head_mix':
        return np.concatenate([z, np.sqrt(.1)*np.linalg.norm(w)/np.sqrt(172)*r], axis=-1)
    raise ValueError(method)


def scoring(values, reference, probs, method, diagonal=False):
    cscores, grams, jacs = [], [], []
    for c in g.CONTEXTS:
        jac = np.stack([values[c | (1 << i)]-values[c & ~(1 << i)] for i in range(g.N)], axis=1)
        residual = values[c]-reference
        delta = g.BITS[g.CHOICES]-g.BITS[c]
        weight = float(probs[c, 0]*(1-probs[c, 0])) if method == 'fisher_logit' else 1.
        gram = jac.T @ jac
        if diagonal:
            score = residual @ residual + 2*(delta @ jac.T) @ residual + delta**2 @ np.diag(gram)
        else:
            score = np.sum((residual + delta @ jac.T)**2, axis=1)
        cscores.append(weight*score)
        grams.append(weight*gram)
        jacs.append(jac)
    return np.array(cscores), np.mean(grams, axis=0), np.array(jacs)


def select(scores):
    indices = sorted(range(len(g.CHOICES)), key=lambda i: (float(scores[i]), g.CHOICES[i]))
    initial = g.CHOICES[indices[0]]
    probes = [initial] + [g.CHOICES[i] for i in indices if (g.CHOICES[i]^initial).bit_count() == 2][:7]
    return {'scores': scores.tolist(), 'initial': initial, 'probes': probes}


def smoke():
    rng = np.random.default_rng(SEED)
    w = rng.normal(size=172)
    j = rng.normal(size=(172, 8))
    pullback_error = float(np.max(abs(j.T @ np.outer(w, w) @ j - np.outer(w @ j, w @ j))))
    assert pullback_error < 1e-9
    W = rng.normal(size=(3, 8)); bias = rng.normal(size=3)
    vals = g.BITS @ W.T + bias
    ref = rng.normal(size=3)
    scores, gram, _ = scoring(vals, ref, np.full((256, 1), .5), 'prelogit')
    assert np.allclose(scores.mean(0), np.sum((vals[g.CHOICES]-ref)**2, axis=1))
    assert np.allclose(gram, W.T @ W)
    assert abs(expected_best(np.array([1., 2., 3.]), 2)-4/3) < 1e-12
    assert len(g.CALIBRATION) == 37 and not set(g.CALIBRATION) & set(g.CHOICES)
    save('SMOKE.json', {'pass': True, 'linear_quadratic_exact': True,
                        'head_pullback_max_error': pullback_error, 'order_statistic_exact': True})


def prepare():
    smoke()
    groups = json.loads((g.PREVIOUS / 'CASES.json').read_text())['groups']
    pools = json.loads((g.PREVIOUS / 'CANDIDATES.json').read_text())['cases']
    data = pd.read_csv(g.PARENT / 'data/ml_wikipedia.csv')
    result = []
    for group in groups:
        for index, original in enumerate(group['cases'][:8]):
            case = dict(original, split='dev' if index < 2 else 'validation')
            eligible = data[data.idx.isin(pools[case['id']])].sort_values(['ts', 'idx'])
            selected = set()
            for node in (case['source'], case['destination']):
                incident = eligible[(eligible.u == node) | (eligible.i == node)]
                if len(incident):
                    selected.add(int(incident.iloc[-1]['idx']))
            for event in reversed(eligible.idx.tolist()):
                if len(selected) == 8:
                    break
                selected.add(int(event))
            assert len(selected) == 8
            rows = data[data.idx.isin(selected)]
            assert (rows.idx <= case['stop']).all() and (rows.ts < case['timestamp']).all()
            case.update(events=sorted(selected), original_candidate_count=len(eligible))
            result.append(case)
    save('CASES.json', {'cases': result, 'seed': SEED, 'methods': METHODS})
    paths = [HERE / n for n in ['run.py', 'PROTOCOL.md', 'COMPARABILITY_REPORT.md',
                                'SCIENTIFIC_CHANGELOG.md', 'CASES.json']]
    paths += [OLD / 'run.py', OLD / 'SOURCE_LOCK.json']
    paths += list(map(Path, json.loads((OLD / 'SOURCE_LOCK.json').read_text())['files']))
    paths += [g.PREVIOUS / 'native' / f"{c['id']}.json" for c in result]
    save('SOURCE_LOCK.json', {**lock_files(paths), 'python': sys.version, 'numpy': np.__version__,
          'torch': torch.__version__, 'device': 'cpu', 'threads': 1, 'seed': SEED})
    print(json.dumps({'prepared': len(result), 'representations': len(METHODS)}), flush=True)


def fit(split):
    verify()
    if split == 'validation':
        g.verify(read('DEV_WINNER_LOCK.json'))
    files = []
    start = time.perf_counter()
    for case in cases(split):
        host = g.Host(g.PARENT / 'frozen_model.pth', stop=case['stop'])
        with torch.no_grad():
            memory = torch.load(g.PREVIOUS / 'states' / f"{case['stop']}.pt", map_location='cpu', weights_only=True)
            ref = capture(host, case, memory)
            attr = json.loads((g.PREVIOUS / 'native' / f"{case['id']}.json").read_text())
            assert abs(ref['logit'][0]-attr['logit']) < 1e-9
            raw = {k: np.full((256, len(ref[k])), np.nan) for k in KEYS}
            for mask in g.CALIBRATION:
                values = replay(host, case, mask)
                for key in KEYS:
                    raw[key][mask] = values[key]
            w = host.model.affinity_score.fc2.weight.detach().numpy().reshape(-1).copy()
            bias = float(host.model.affinity_score.fc2.bias)
        stdev = raw['prelogit'][g.CALIBRATION].std(axis=0)
        scale = np.maximum(stdev, max(.1*np.sqrt(np.mean(stdev**2)), 1e-12))
        selections, geometry, audits = {}, {}, {}
        rng = np.random.default_rng(SEED+int(case['id']))
        boot = rng.integers(0, len(g.CONTEXTS), (32, len(g.CONTEXTS)))
        matrices = {}; jacobians = {}
        for method in METHODS + ['logit_diagonal', 'probability_diagonal']:
            base = method.removesuffix('_diagonal')
            v = transform(raw, base, w, scale); rref = transform(ref, base, w, scale)
            cscores, matrix, jac = scoring(v, rref, raw['probability'], base, method.endswith('_diagonal'))
            selection = select(cscores.mean(axis=0))
            selections[method] = selection
            eig = np.linalg.eigvalsh(matrix).clip(0)
            trace = eig.sum()
            prob = eig[eig > 0]/trace if trace else np.array([1.])
            boot_initials = [select(cscores[b].mean(axis=0))['initial'] for b in boot]
            geometry[method] = {'matrix': matrix.tolist(), 'eigenvalues': eig.tolist(),
                'rank': int(np.sum(eig > max(eig[-1]*1e-10, 1e-20))),
                'effective_rank': float(np.exp(-np.sum(prob*np.log(prob)))),
                'bootstrap_agreement': float(np.mean(np.array(boot_initials) == selection['initial'])),
                'bootstrap_initials': boot_initials, 'output_dim': v.shape[1]}
            matrices[method] = matrix; jacobians[method] = jac
        pullback = np.mean([j.T @ np.outer(w, w) @ j for j in jacobians['prelogit']], axis=0)
        audits['head_pullback_relative_error'] = float(np.linalg.norm(pullback-matrices['logit']) / max(np.linalg.norm(matrices['logit']), 1e-12))
        audits['decoder_calibration_max_error'] = float(np.max(abs(raw['prelogit'][g.CALIBRATION] @ w+bias-raw['logit'][g.CALIBRATION, 0])))
        assert audits['head_pullback_relative_error'] < 1e-9 and audits['decoder_calibration_max_error'] < 1e-10
        # Householder reflection is an exact orthogonal change of coordinates.
        u = rng.normal(size=172); u /= np.linalg.norm(u)
        rotated = jacobians['prelogit']-2*u[None, :, None]*np.einsum('d,cdi->ci', u, jacobians['prelogit'])[:, None, :]
        rotated_a = np.mean([j.T @ j for j in rotated], axis=0)
        audits['rotation_relative_error'] = float(np.linalg.norm(rotated_a-matrices['prelogit'])/max(np.linalg.norm(matrices['prelogit']), 1e-12))
        assert audits['rotation_relative_error'] < 1e-10
        selections['recency'] = select(-g.BITS[g.CHOICES] @ np.arange(8))
        contrib = np.array([attr['contributions'].get(str(e), 0.) for e in case['events']])
        selections['native_lrp_restricted'] = select(np.array([g.kl(ref['logit'][0], float(g.BITS[m] @ contrib)) for m in g.CHOICES]))
        path = HERE / 'fit' / f"{case['id']}.npz"
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **raw, **{'ref_'+k: v for k, v in ref.items()}, w=w, bias=bias, scale=scale)
        name = f"fit/{case['id']}.json"
        save(name, {'case': case, 'selections': selections, 'geometry': geometry, 'audits': audits})
        files += [path, HERE / name]
        print(json.dumps({'phase': 'fit', 'split': split, 'case': case['id'], 'seconds': time.perf_counter()-start}), flush=True)
        del host, memory
    save(f'{split.upper()}_SELECTION_LOCK.json', {**lock_files(files), 'seconds': time.perf_counter()-start})


def evaluate(split):
    verify(); g.verify(read(f'{split.upper()}_SELECTION_LOCK.json'))
    if split == 'validation':
        g.verify(read('DEV_WINNER_LOCK.json'))
    start = time.perf_counter(); audits = []
    for case in cases(split):
        fitdata = np.load(HERE / 'fit' / f"{case['id']}.npz")
        raw = {k: fitdata[k].copy() for k in KEYS}
        host = g.Host(g.PARENT / 'frozen_model.pth', stop=case['stop'])
        with torch.no_grad():
            for mask in range(256):
                if mask not in g.CALIBRATION:
                    values = replay(host, case, mask)
                    for key in KEYS:
                        raw[key][mask] = values[key]
            repeats = []
            for mask in [0, 255, g.CHOICES[0], g.CHOICES[-1]]:
                again = replay(host, case, mask)
                repeats.append(max(float(np.max(abs(again[k]-raw[k][mask]))) for k in KEYS))
        assert max(repeats) < 1e-10
        assert all(np.isfinite(v).all() for v in raw.values())
        errors = []
        # Audit binary interpolation, AD derivatives and interior finite differences
        # for every representation, sharing the exact replay table.
        for method in METHODS:
            v = transform(raw, method, fitdata['w'], fitdata['scale'])
            values = torch.tensor(v, dtype=torch.float64)
            c = g.CONTEXTS[int(case['event']) % 9]
            a = torch.tensor(g.BITS[c])
            jac = torch.autograd.functional.jacobian(lambda x: g.extension(x, values), a)
            expected = np.stack([v[c | (1 << i)]-v[c & ~(1 << i)] for i in range(8)], axis=1)
            err = float(np.max(abs(jac.numpy()-expected))); assert err < 1e-9
            x = torch.full((8,), .4, dtype=torch.float64)
            d = torch.tensor(np.arange(1, 9)/np.linalg.norm(np.arange(1, 9)))
            _, tangent = torch.autograd.functional.jvp(lambda q: g.extension(q, values), x, d)
            fd = (g.extension(x+1e-5*d, values)-g.extension(x-1e-5*d, values))/(2e-5)
            fd_error = float((fd-tangent).abs().max())
            assert fd_error < 1e-7 + 1e-5*float(tangent.abs().max())
            # All binary weights are the identity; direct equality at two vertices.
            binary = max(float((g.extension(torch.tensor(g.BITS[m]), values)-values[m]).abs().max()) for m in [0, 255])
            assert binary == 0
            errors.append({'method': method, 'jacobian_max_error': err, 'fd_max_error': fd_error, 'binary_error': binary})
        path = HERE / 'outcomes' / f"{case['id']}.npz"; path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **raw)
        audits.append({'case': case['id'], 'repeat_error': max(repeats), 'representations': errors})
        print(json.dumps({'phase': 'evaluate', 'split': split, 'case': case['id'], 'seconds': time.perf_counter()-start}), flush=True)
        del host
    g.verify(read(f'{split.upper()}_SELECTION_LOCK.json'))
    save(f'{split.upper()}_AUDIT.json', {'pass': True, 'cases': audits, 'seconds': time.perf_counter()-start,
         'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def expected_best(errors, k):
    ordered = np.sort(errors); n = len(ordered)
    weights = np.array([math.comb(n-r-1, k-1)/math.comb(n, k) for r in range(n-k+1)])
    assert abs(weights.sum()-1) < 1e-12
    return float(ordered[:len(weights)] @ weights)


def correlation(x, y):
    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return None
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def report(split):
    verify(); g.verify(read(f'{split.upper()}_SELECTION_LOCK.json'))
    rows = []; diagnostics = []
    for case in cases(split):
        fitted = read(f"fit/{case['id']}.json")
        f = np.load(HERE / 'fit' / f"{case['id']}.npz")
        raw = dict(np.load(HERE / 'outcomes' / f"{case['id']}.npz"))
        ref = {k: f['ref_'+k] for k in KEYS}
        errors = np.abs(raw['probability'][:, 0]-ref['probability'][0])
        actual = errors[g.CHOICES]; oracle = float(min(actual))
        for method, s in fitted['selections'].items():
            score = np.array(s['scores']); base = method.removesuffix('_diagonal')
            owncorr = None; ownp = None
            if base in METHODS:
                v = transform(raw, base, f['w'], f['scale'])
                rref = transform(ref, base, f['w'], f['scale'])
                true_dist = np.sum((v[g.CHOICES]-rref)**2, axis=1)
                owncorr = correlation(score, true_dist)
                ownp = float(actual[np.argmin(true_dist)])
            for suffix, mask in [('', s['initial']), ('_replay8', min(s['probes'], key=lambda m: (errors[m], m)))]:
                rows.append({'case': case['id'], 'stop': case['stop'], 'split': split,
                  'method': method+suffix, 'mask': mask, 'probability_error': float(errors[mask]),
                  'logit_error': float(abs(raw['logit'][mask, 0]-ref['logit'][0])),
                  'oracle_regret': float(errors[mask]-oracle),
                  'probability_rank_correlation': correlation(score, actual),
                  'representation_rank_correlation': owncorr,
                  'exact_representation_choice_probability_error': ownp,
                  'bootstrap_agreement': fitted['geometry'].get(method, {}).get('bootstrap_agreement'),
                  'rank': fitted['geometry'].get(method, {}).get('rank')})
        for method, err in [('random_mean', float(actual.mean())),
                            ('random_search8_expectation', expected_best(actual, 8)),
                            ('random_search45_expectation', expected_best(actual, 45)),
                            ('oracle_probability', oracle)]:
            rows.append({'case': case['id'], 'stop': case['stop'], 'split': split, 'method': method,
                         'probability_error': err, 'oracle_regret': err-oracle})
        diagnostics.append({'case': case['id'], 'ref_p': float(ref['probability'][0]),
             'candidate_pool_error': float(errors[255]), 'oracle_error': oracle})
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / f'{split}_per_case.csv', index=False)
    numeric = ['probability_error', 'logit_error', 'oracle_regret', 'probability_rank_correlation',
               'representation_rank_correlation', 'exact_representation_choice_probability_error',
               'bootstrap_agreement', 'rank']
    summary = frame.groupby('method')[numeric].mean().sort_values('probability_error')
    summary.to_csv(HERE / f'{split}_summary.csv')
    save(f'{split}_diagnostics.json', diagnostics)
    if split == 'dev':
        winner = sorted(METHODS, key=lambda m: (summary.loc[m, 'probability_error'], m))[0]
        save('DEV_WINNER.json', {'winner': winner, 'criterion': 'dev initial mean absolute probability error',
              'validation_unread': True, 'development_ranking': summary.loc[METHODS].probability_error.sort_values().to_dict()})
        save('DEV_WINNER_LOCK.json', lock_files([HERE / 'DEV_WINNER.json', HERE / 'dev_summary.csv', HERE / 'DEV_SELECTION_LOCK.json']))
    print(summary[['probability_error', 'probability_rank_correlation']].to_string(), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'fit', 'evaluate', 'report'])
    parser.add_argument('--split', choices=['dev', 'validation'], default='dev')
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare()
    else:
        globals()[args.phase](args.split)
