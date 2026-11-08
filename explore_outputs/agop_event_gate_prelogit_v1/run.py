"""Small exact event-retention AGOP experiment; see PROTOCOL.md for semantics."""
import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ANCHOR = Path('/home/chenruizhang/.paseo/worktrees/1i2uat4y/old-camel')
PARENT = ANCHOR / 'explore_outputs/agop_mem_native_v1'
PREVIOUS = ANCHOR / 'explore_outputs/agop_geometry_explainer_v1'
sys.path.insert(0, str(PARENT))
from native import Host, SOURCE

SEED = 2026110308
N, K = 8, 3
FULL = (1 << N) - 1
CONTEXTS = [FULL] + [FULL ^ (1 << i) for i in range(N)]
CALIBRATION = sorted({c ^ (1 << i) for c in CONTEXTS for i in range(N)} | set(CONTEXTS))
CHOICES = [sum(1 << i for i in indices) for indices in itertools.combinations(range(N), K)]
BITS = ((np.arange(1 << N)[:, None] >> np.arange(N)) & 1).astype(np.float64)


def write(name, value):
    path = HERE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read(name):
    return json.loads((HERE / name).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(lock):
    for path, digest in lock['files'].items():
        assert sha(path) == digest, f'Changed frozen source/artifact: {path}'


def kept(mask, events):
    return [e for i, e in enumerate(events) if mask & (1 << i)]


def probability(z):
    return float(np.exp(-np.logaddexp(0., -z)))


def kl(zref, z):
    return float(max(0., np.logaddexp(0., -z) + (1-probability(zref))*z
                     - np.logaddexp(0., -zref) - (1-probability(zref))*zref))


def prepare():
    groups = json.loads((PREVIOUS / 'CASES.json').read_text())['groups']
    pools = json.loads((PREVIOUS / 'CANDIDATES.json').read_text())['cases']
    data = pd.read_csv(PARENT / 'data/ml_wikipedia.csv')
    cases = []
    for group in groups:
        for original in group['cases'][:2]:
            case = dict(original)
            eligible = data[data.idx.isin(pools[case['id']])].sort_values(['ts', 'idx'])
            selected = set()
            for node in (case['source'], case['destination']):
                incident = eligible[(eligible.u == node) | (eligible.i == node)]
                if len(incident):
                    selected.add(int(incident.iloc[-1]['idx']))
            for event in reversed(eligible.idx.tolist()):
                if len(selected) == N:
                    break
                selected.add(int(event))
            case['events'] = sorted(selected)
            assert len(selected) == N
            rows = data[data.idx.isin(selected)]
            assert (rows.idx <= case['stop']).all() and (rows.ts < case['timestamp']).all()
            case['original_candidate_count'] = len(eligible)
            cases.append(case)
    assert len(CALIBRATION) == 37 and all(m.bit_count() >= 6 for m in CALIBRATION)
    assert not set(CALIBRATION) & set(CHOICES)
    write('CASES.json', {'seed': SEED, 'contexts': CONTEXTS, 'calibration_masks': CALIBRATION,
                        'keep3_masks': CHOICES, 'cases': cases})
    paths = [HERE / name for name in ['run.py', 'PROTOCOL.md', 'COMPARABILITY_REPORT.md',
                                      'SCIENTIFIC_CHANGELOG.md', 'CASES.json']]
    paths += [PARENT / name for name in ['native.py', 'frozen_model.pth', 'data/ml_wikipedia.csv',
                                        'data/ml_wikipedia.npy', 'data/ml_wikipedia_node.npy']]
    paths += list((SOURCE / 'model').glob('*.py')) + list((SOURCE / 'modules').glob('*.py'))
    paths += [SOURCE / 'utils/utils.py', PREVIOUS / 'CASES.json', PREVIOUS / 'CANDIDATES.json']
    for case in cases:
        paths += [PREVIOUS / 'states' / f"{case['stop']}.pt",
                  PREVIOUS / 'native' / f"{case['id']}.json"]
    write('SOURCE_LOCK.json', {'anchor_commit': '6e411f16024d6a9c6bcf32188f6cf5de0239718b',
          'files': {str(p): sha(p) for p in paths}, 'python': sys.version,
          'torch': torch.__version__, 'numpy': np.__version__, 'platform': platform.platform(),
          'execution_device': 'cpu', 'threads': 1})
    print(json.dumps({'phase': 'prepare', 'cases': cases}), flush=True)


def output(host, case, memory):
    captured = []
    handle = host.model.affinity_score.act.register_forward_hook(
        lambda module, inputs, result: captured.append(result.detach().cpu().numpy().reshape(-1)))
    try:
        z = float(host.logit(case, memory))
    finally:
        handle.remove()
    r = captured[-1]
    assert r.shape == (172,) and np.isfinite(r).all() and np.isfinite(z)
    return {'r': r.tolist(), 'z': z, 'p': probability(z)}


def native_output(host, case, mask):
    events = kept(mask, case['events'])
    memory = host.replay_selected(events, native=True)
    with host.selected_neighbors(events):
        return output(host, case, memory)


def metric(reference, value):
    rref, r = np.asarray(reference['r']), np.asarray(value['r'])
    return {'probability_error': abs(reference['p']-value['p']),
            'logit_error': abs(reference['z']-value['z']),
            'prelogit_relative_l2': float(np.linalg.norm(r-rref)/max(np.linalg.norm(rref), 1e-12))}


def fitted_scores(calibration, reference, contexts, kind='r', diagonal=False):
    score = np.zeros(len(CHOICES))
    a_matrix = np.zeros((N, N))
    jacs = []
    reference = np.atleast_1d(reference[kind])
    for c in contexts:
        base = np.atleast_1d(calibration[str(c)][kind])
        jac = np.stack([np.atleast_1d(calibration[str(c | (1 << i))][kind])
                        - np.atleast_1d(calibration[str(c & ~(1 << i))][kind])
                        for i in range(N)], axis=1)
        delta = BITS[CHOICES] - BITS[c]
        residual = base-reference
        gram = jac.T @ jac
        if diagonal:
            score += (residual @ residual + 2*(delta @ jac.T) @ residual
                      + delta**2 @ np.diag(gram))
        else:
            score += np.sum((residual + delta @ jac.T)**2, axis=1)
        a_matrix += gram
        jacs.append(jac)
    return score/len(contexts), a_matrix/len(contexts), np.stack(jacs)


def fit():
    verify(read('SOURCE_LOCK.json'))
    start = time.perf_counter()
    files = {}
    for case in read('CASES.json')['cases']:
        begin = time.perf_counter()
        host = Host(PARENT / 'frozen_model.pth', stop=case['stop'])
        with torch.no_grad():
            memory = torch.load(PREVIOUS / 'states' / f"{case['stop']}.pt", map_location='cpu', weights_only=True)
            reference = output(host, case, memory)
            cached_z = json.loads((PREVIOUS / 'native' / f"{case['id']}.json").read_text())['logit']
            assert abs(reference['z']-cached_z) < 1e-9
            del memory
            calibration = {str(mask): native_output(host, case, mask) for mask in CALIBRATION}
        method_scores, geometry = {}, {}
        for method, contexts, kind, diag in [
            ('prelogit_joint', CONTEXTS, 'r', False),
            ('prelogit_single_context', [FULL], 'r', False),
            ('prelogit_diagonal', CONTEXTS, 'r', True),
            ('probability_joint', CONTEXTS, 'p', False),
        ]:
            scores, matrix, jac = fitted_scores(calibration, reference, contexts, kind, diag)
            method_scores[method] = scores
            spectrum = np.linalg.eigvalsh(matrix)[::-1]
            geometry[method] = {'matrix': matrix.tolist(), 'spectrum': spectrum.tolist(),
                                'rank': int((spectrum > max(spectrum[0]*1e-10, 1e-20)).sum()),
                                'jacobians': jac.tolist(), 'contexts': contexts, 'kind': kind}
        method_scores['recency'] = -BITS[CHOICES] @ np.arange(N)
        attribution = json.loads((PREVIOUS / 'native' / f"{case['id']}.json").read_text())
        contributions = np.array([attribution['contributions'].get(str(e), 0.) for e in case['events']])
        method_scores['native_lrp_restricted'] = np.array([
            kl(reference['z'], float(BITS[mask] @ contributions)) for mask in CHOICES])
        selections = {}
        for method, scores in method_scores.items():
            ranking = sorted(range(len(CHOICES)), key=lambda i: (float(scores[i]), kept(CHOICES[i], case['events'])))
            initial = CHOICES[ranking[0]]
            alternatives = [CHOICES[i] for i in ranking
                            if (CHOICES[i] ^ initial).bit_count() == 2][:7]
            assert len(alternatives) == 7
            selections[method] = {'initial_mask': initial, 'initial_events': kept(initial, case['events']),
                                   'refinement_probes': [initial] + alternatives,
                                   'scores': scores.tolist()}
        rng = np.random.default_rng(SEED + case['event'])
        random_proposals = rng.permutation(CHOICES).astype(int).tolist()
        result = {'case': case, 'reference': reference, 'reference_cache_error': abs(reference['z']-cached_z),
                  'calibration': calibration, 'geometry': geometry, 'selections': selections,
                  'random_search8': random_proposals[:8], 'random_search45': random_proposals[:45],
                  'base_error': metric(reference, calibration[str(FULL)]),
                  'seconds': time.perf_counter()-begin, 'native_calibration_replays': len(calibration)}
        name = f"fit/{case['id']}.json"
        write(name, result)
        files[str(HERE / name)] = sha(HERE / name)
        print(json.dumps({'phase': 'fit', 'case': case['id'], 'seconds': result['seconds'],
                          'ranks': {m: g['rank'] for m, g in geometry.items()}}), flush=True)
        del host
    write('SELECTION_LOCK.json', {'files': files, 'all_six_locked_before_keep3_evaluation': True,
          'fit_seconds': time.perf_counter()-start, 'fit_max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def extension(a, values):
    bits = torch.tensor(BITS, dtype=a.dtype)
    weights = torch.where(bits.bool(), a[None, :], 1-a[None, :]).prod(dim=1)
    return weights @ values


def gate_audit(values, fit_record):
    values = torch.tensor(values, dtype=torch.float64)
    binary_error = max(float((extension(torch.tensor(row), values)-values[i]).abs().max())
                       for i, row in enumerate(BITS))
    ad_error = 0.
    for index, context in enumerate(CONTEXTS):
        jac = torch.autograd.functional.jacobian(lambda a: extension(a, values),
                                                 torch.tensor(BITS[context]))
        expected = torch.tensor(fit_record['geometry']['prelogit_joint']['jacobians'][index], dtype=torch.float64)
        ad_error = max(ad_error, float((jac-expected).abs().max()))
    rng = np.random.default_rng(SEED + int(fit_record['case']['id']))
    differences = []
    for _ in range(3):
        a = torch.tensor(rng.uniform(.15, .85, N))
        d = torch.tensor(rng.normal(size=N)); d /= d.norm()
        _, tangent = torch.autograd.functional.jvp(lambda x: extension(x, values), a, d)
        for eps in (1e-5, 1e-6):
            fd = (extension(a+eps*d, values)-extension(a-eps*d, values))/(2*eps)
            error = float((tangent-fd).abs().max())
            tol = 1e-7 + 1e-5*float(tangent.abs().max())
            differences.append({'epsilon': eps, 'max_error': error, 'tolerance': tol, 'pass': error <= tol})
    return {'binary_256_max_error': binary_error, 'vertex_jacobian_max_error': ad_error,
            'finite_differences': differences,
            'pass': binary_error < 1e-12 and ad_error < 1e-9 and all(x['pass'] for x in differences)}


def evaluate():
    verify(read('SOURCE_LOCK.json')); verify(read('SELECTION_LOCK.json'))
    started = time.perf_counter()
    for case in read('CASES.json')['cases']:
        begin = time.perf_counter()
        fitted = read(f"fit/{case['id']}.json")
        host = Host(PARENT / 'frozen_model.pth', stop=case['stop'])
        table = dict(fitted['calibration'])
        with torch.no_grad():
            for mask in range(1 << N):
                if str(mask) not in table:
                    table[str(mask)] = native_output(host, case, mask)
                if mask and mask % 64 == 0:
                    print(json.dumps({'phase': 'enumeration', 'case': case['id'], 'through_mask': mask,
                                      'seconds': time.perf_counter()-begin}), flush=True)
            repeat_errors = []
            for mask in [0, FULL, CHOICES[0], CHOICES[-1]]:
                replay = native_output(host, case, mask)
                repeat_errors.append(float(np.max(np.abs(np.asarray(replay['r'])-table[str(mask)]['r']))))
        audit = gate_audit([table[str(m)]['r'] for m in range(1 << N)], fitted)
        audit['repeated_native_max_error'] = max(repeat_errors)
        audit['pass'] = audit['pass'] and max(repeat_errors) < 1e-10
        write(f"outcomes/{case['id']}.json", {'case': case, 'table': table, 'audit': audit,
              'seconds': time.perf_counter()-begin, 'new_replays': 256-len(CALIBRATION), 'repeat_replays': 4})
        print(json.dumps({'phase': 'evaluated', 'case': case['id'], 'seconds': time.perf_counter()-begin,
                          'audit_pass': audit['pass']}), flush=True)
        del host
    verify(read('SELECTION_LOCK.json'))
    write('EVALUATION_AUDIT.json', {'all_pass': all(read(f"outcomes/{c['id']}.json")['audit']['pass']
          for c in read('CASES.json')['cases']), 'selection_files_unchanged': True,
          'seconds': time.perf_counter()-started,
          'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def report():
    verify(read('SOURCE_LOCK.json')); verify(read('SELECTION_LOCK.json'))
    rows, diagnostics, correction = [], [], []
    for case in read('CASES.json')['cases']:
        fit_record = read(f"fit/{case['id']}.json")
        outcomes = read(f"outcomes/{case['id']}.json")['table']
        ref = fit_record['reference']
        real = {mask: metric(ref, outcomes[str(mask)]) for mask in CHOICES}
        for method, selection in fit_record['selections'].items():
            initial = selection['initial_mask']
            best = min(selection['refinement_probes'], key=lambda m: (real[m]['probability_error'], kept(m, case['events'])))
            for label, mask in [(method, initial), (method+'_replay8', best)]:
                rows.append({'case': case['id'], 'stop': case['stop'], 'method': label,
                             'mask': mask, 'events': str(kept(mask, case['events'])), **real[mask]})
            actual = np.array([real[m]['probability_error'] for m in CHOICES])
            predicted = np.asarray(selection['scores'])
            if np.ptp(predicted) > 0 and np.ptp(actual) > 0:
                corr = float(pd.Series(predicted).rank().corr(pd.Series(actual).rank()))
            else:
                corr = None
            correction.append({'case': case['id'], 'method': method, 'initial_error': real[initial]['probability_error'],
                               'replay8_error': real[best]['probability_error'],
                               'score_probability_error_spearman': corr})
        for label in ['random_search8', 'random_search45']:
            best = min(fit_record[label], key=lambda m: (real[m]['probability_error'], kept(m, case['events'])))
            rows.append({'case': case['id'], 'stop': case['stop'], 'method': label,
                         'mask': best, 'events': str(kept(best, case['events'])), **real[best]})
        best = min(CHOICES, key=lambda m: (real[m]['probability_error'], kept(m, case['events'])))
        rows.append({'case': case['id'], 'stop': case['stop'], 'method': 'oracle_probability',
                     'mask': best, 'events': str(kept(best, case['events'])), **real[best]})
        rows.append({'case': case['id'], 'stop': case['stop'], 'method': 'random_exact_mean',
                     'mask': -1, 'events': 'mean of all 56 sets',
                     **{key: float(np.mean([v[key] for v in real.values()])) for key in real[best]}})
        diagnostics.append({'case': case['id'], 'reference_probability': ref['p'],
                            'eight_event_base_probability_error': fit_record['base_error']['probability_error'],
                            'eight_event_base_prelogit_relative_l2': fit_record['base_error']['prelogit_relative_l2'],
                            'prelogit_joint_rank': fit_record['geometry']['prelogit_joint']['rank'],
                            'probability_joint_rank': fit_record['geometry']['probability_joint']['rank']})
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / 'per_case.csv', index=False)
    pd.DataFrame(correction).to_csv(HERE / 'correction.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(HERE / 'diagnostics.csv', index=False)
    summary = frame.groupby('method')[['probability_error', 'logit_error', 'prelogit_relative_l2']].mean()
    summary.to_csv(HERE / 'summary.csv')
    primary = frame[frame.method == 'prelogit_joint'].set_index('case')
    paired = {}
    for method in ['probability_joint', 'prelogit_single_context', 'prelogit_diagonal', 'recency', 'native_lrp_restricted']:
        control = frame[frame.method == method].set_index('case')
        delta = primary.probability_error-control.probability_error
        paired[method] = {'mean_difference': float(delta.mean()), 'wins': int((delta < -1e-12).sum()),
                          'ties': int((abs(delta) <= 1e-12).sum()), 'losses': int((delta > 1e-12).sum())}
    write('RESULTS.json', {'summary': summary.to_dict(orient='index'), 'paired_primary': paired,
                          'diagnostics': diagnostics, 'audit': read('EVALUATION_AUDIT.json'),
                          'fit': {k: v for k, v in read('SELECTION_LOCK.json').items() if k != 'files'}})
    print(summary.to_string(), flush=True)
    print(json.dumps({'paired': paired, 'audit': read('EVALUATION_AUDIT.json')}, indent=2), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'fit', 'evaluate', 'report'])
    globals()[parser.parse_args().phase]()
