"""Cache-first, locked full-AGOP selection and native removal evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from selector import select, top

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VALIDATION = HERE.parent / 'agop_validation_v1'
COMPLETION = HERE.parent / 'agop_tgn_completion_v1'
PATHS = {
    'wikipedia_tgat': VALIDATION / 'runs_resolution_v1/wikipedia_tgat',
    'reddit_tgat': VALIDATION / 'runs/reddit_tgat',
    'wikipedia_tgn': COMPLETION / 'runs_v2/wikipedia_tgn',
    'reddit_tgn': COMPLETION / 'runs_v2/reddit_tgn',
}
FRACTIONS = (.1, .25, .5)
LABELS = {
    'full_agop': 'Full AGOP joint', 'agop_diagonal': 'AGOP diagonal',
    'mean_abs_gradient': 'Mean absolute gradient',
    'gradient_joint': 'Single gradient joint', 'gradient': 'Single gradient top-k',
    'recent': 'Recency', 'mean_gradient': 'Absolute mean gradient',
    'agop_rank2': 'AGOP rank-2 per-event',
    'integrated_gradients': 'Integrated Gradients (64)',
    'attention_sum': 'Attention sum', 'random': 'Random (32 average)',
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    with path.open('x') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def campaign():
    sys.path.insert(0, str(VALIDATION))
    import campaign as c
    return c


def prepare():
    c = campaign()
    hashes = {}
    settings = {}
    for setting, source in PATHS.items():
        old = c.locked(source)
        for path, expected in old['hashes'].items():
            if path in hashes and hashes[path] != expected:
                raise RuntimeError('Conflicting inherited source hash')
            hashes[path] = expected
        for asset in old['assets'].values():
            hashes[asset['path']] = asset['sha256']
        score, evaluation, audit, qualification = [read(source / name) for name in
            ('scores.json', 'evaluation.json', 'audit.json', 'qualification.json')]
        assert qualification['passed'] and audit['passed']
        assert score['plan_sha256'] == digest(source / 'plan.json')
        assert score['qualification_sha256'] == digest(source / 'qualification.json')
        assert evaluation['plan_sha256'] == digest(source / 'plan.json')
        assert evaluation['scores_sha256'] == digest(source / 'scores.json')
        assert audit['evaluation_sha256'] == digest(source / 'evaluation.json')
        assert audit['native_forward_calls'] == evaluation['native_calls']
        assert len(old['cases']) == len(score['cases']) == len(evaluation['cases']) == 20
        names = ['plan.json', 'scores.json', 'evaluation.json', 'audit.json', 'qualification.json']
        if setting.endswith('_tgn'):
            names += ['qualification_forward_audit.json', 'scoring_forward_audit.json']
        for name in names:
            hashes[str(source / name)] = digest(source / name)
        settings[setting] = {'source': str(source), 'query_ids': [s['event_id'] for s in score['cases']]}
    for name in ('PROTOCOL.md', 'selector.py', 'test_selector.py', 'full_matrix.py', 'unit_tests.log'):
        hashes[str(HERE / name)] = digest(HERE / name)
    for dataset in ('wikipedia', 'reddit'):
        assert settings[dataset + '_tgat']['query_ids'] == settings[dataset + '_tgn']['query_ids']
    write(HERE / 'plan.json', {
        'anchor_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'settings': settings, 'hashes': hashes, 'fractions': FRACTIONS, 'primary_fraction': .25,
        'new_gradient_evaluations': 0, 'environment': {'python': sys.version, 'numpy': np.__version__},
        'status': 'locked_before_selections_and_new_native_outcomes',
    })
    print(json.dumps({'prepared': list(settings), 'locked_files': len(hashes)}), flush=True)


def locked():
    plan = read(HERE / 'plan.json')
    for path, expected in plan['hashes'].items():
        if digest(path) != expected:
            raise RuntimeError(f'Locked artifact changed: {path}')
    return plan


def selection_rows(score):
    events = score['events']
    gs = np.asarray(score['context_gradients'], dtype=float)
    assert gs.shape == (3, 16, len(events))
    np.testing.assert_allclose((gs ** 2).mean(1), score['scores']['agop_diagonal'], rtol=1e-12, atol=1e-12)
    rows = []
    for fraction in FRACTIONS:
        count = max(1, int(np.ceil(fraction * len(events))))
        methods = {}
        for name, repetitions in score['scores'].items():
            methods[name] = [{'deleted': sorted(events[i] for i in top(values, count, events))}
                             for values in repetitions]
        methods['full_agop'] = [select(g, count, events) for g in gs]
        methods['gradient_joint'] = [select(np.asarray(score['gradient'])[None, :], count, events)]
        rows.append({'fraction': fraction, 'count': count, 'methods': methods})
    return {'event_id': score['event_id'], 'events': events, 'full_logit': score['full_logit'], 'budgets': rows}


def selections():
    locked()
    for setting, source in PATHS.items():
        out = HERE / setting
        out.mkdir(exist_ok=False)
        start = time.perf_counter()
        cases = []
        for score in read(source / 'scores.json')['cases']:
            cases.append(selection_rows(score))
            print(json.dumps({'selection': setting, 'queries': len(cases)}), flush=True)
        write(out / 'selections.json', {'cases': cases, 'seconds': time.perf_counter() - start,
              'plan_sha256': digest(HERE / 'plan.json'), 'scores_sha256': digest(source / 'scores.json')})
    # All four sets of proposals are frozen before any new native evaluation.
    write(HERE / 'selection_lock.json', {str(HERE / key / 'selections.json'):
          digest(HERE / key / 'selections.json') for key in PATHS})


def check_selections():
    locked()
    for path, expected in read(HERE / 'selection_lock.json').items():
        assert digest(path) == expected


def evaluate(setting):
    check_selections()
    c = campaign()
    dataset, backbone = setting.split('_')
    host = c.Host(dataset, backbone)  # Original native forward; correction never imported.
    source = PATHS[setting]
    selected = read(HERE / setting / 'selections.json')
    old_scores = read(source / 'scores.json')['cases']
    old_evaluation = read(source / 'evaluation.json')['cases']
    start = time.perf_counter()
    calls = 0
    rows = []
    for case, score, old in zip(selected['cases'], old_scores, old_evaluation, strict=True):
        assert case['events'] == score['events'] == old['events']
        assert case['event_id'] == score['event_id'] == old['event_id']
        target = host.target(case['event_id'])
        support = set(case['events'])
        baseline = host.logit(target, support)
        calls += 1
        assert baseline == score['full_logit'] == old['full_logit']
        cache = {tuple(r['deleted']): r['logit'] for r in old['native_sets']}
        used = {(): {'deleted': [], 'logit': baseline, 'source': 'new_baseline'}}
        for budget in case['budgets']:
            for name, repetitions in budget['methods'].items():
                for rep in repetitions:
                    key = tuple(rep['deleted'])
                    assert len(key) == len(set(key)) == budget['count'] and set(key) <= support
                    if key in used:
                        value = used[key]['logit']
                    elif key in cache:
                        value = cache[key]
                        used[key] = {'deleted': list(key), 'logit': value, 'source': 'audited_prior_cache'}
                    else:
                        assert calls < 260 and time.perf_counter() - start < 1800
                        value = host.logit(target, support - set(key))
                        calls += 1
                        used[key] = {'deleted': list(key), 'logit': value, 'source': 'new_selection'}
                    assert np.isfinite(value)
                    rep.update(logit=value, absolute_change=abs(baseline - value))
        host.check_state()
        case['native_sets'] = list(used.values())
        rows.append(case)
        print(json.dumps({'evaluation': setting, 'queries': len(rows), 'new_native_calls': calls}), flush=True)
    write(HERE / setting / 'evaluation.json', {'cases': rows, 'new_native_calls': calls,
          'seconds': time.perf_counter() - start,
          'selections_sha256': digest(HERE / setting / 'selections.json'),
          'selection_lock_sha256': digest(HERE / 'selection_lock.json'),
          'prior_evaluation_sha256': digest(source / 'evaluation.json')})


def audit(setting):
    check_selections()
    c = campaign()
    dataset, backbone = setting.split('_')
    host = c.Host(dataset, backbone)  # Separately loaded, unmodified model.
    out = HERE / setting
    evaluation = read(out / 'evaluation.json')
    assert evaluation['selections_sha256'] == digest(out / 'selections.json')
    assert evaluation['selection_lock_sha256'] == digest(HERE / 'selection_lock.json')
    scores = read(PATHS[setting] / 'scores.json')['cases']
    frozen = read(out / 'selections.json')['cases']
    calls = checks = 0
    maximum = 0.
    start = time.perf_counter()
    for case, score, saved in zip(evaluation['cases'], scores, frozen, strict=True):
        recomputed = selection_rows(score)
        assert recomputed == saved
        target = host.target(case['event_id'])
        support = set(case['events'])
        assert case['events'] == saved['events'] and case['event_id'] == saved['event_id']
        cache = {tuple(s['deleted']): s['logit'] for s in case['native_sets']}
        assert len(cache) == len(case['native_sets'])
        assert cache[()] == case['full_logit'] == saved['full_logit']
        for deleted, value in cache.items():
            observed = host.logit(target, support - set(deleted))
            calls += 1
            maximum = max(maximum, abs(observed - value))
        for budget, prior in zip(case['budgets'], saved['budgets'], strict=True):
            assert budget['fraction'] == prior['fraction'] and budget['count'] == prior['count']
            for name, reps in budget['methods'].items():
                for rep, original in zip(reps, prior['methods'][name], strict=True):
                    assert rep['deleted'] == original['deleted']
                    assert rep['logit'] == cache[tuple(rep['deleted'])]
                    assert rep['absolute_change'] == abs(case['full_logit'] - rep['logit'])
                    checks += 1
        host.check_state()
        assert calls <= 3750 and time.perf_counter() - start < 1800
        print(json.dumps({'audit': setting, 'query': case['event_id'], 'replays': calls,
                          'max_error': maximum}), flush=True)
    assert maximum <= 1e-6
    write(out / 'audit.json', {'passed': True, 'replay_calls': calls, 'selection_checks': checks,
          'max_logit_error': maximum, 'separately_loaded_model': True,
          'state_checks_passed': True, 'seconds': time.perf_counter() - start,
          'evaluation_sha256': digest(out / 'evaluation.json')})


def bootstrap(values, primary=False):
    values = np.asarray(values)
    assert values.shape == (20,) and np.isfinite(values).all()
    indices = np.random.default_rng(20261027).integers(0, 20, (10000, 20))
    means = values[indices].mean(1)
    result = {'mean': float(values.mean()), 'ci95': np.quantile(means, [.025, .975]).tolist(),
              'wins': int(sum(values > 1e-12)), 'ties': int(sum(abs(values) <= 1e-12)),
              'losses': int(sum(values < -1e-12))}
    if primary:
        result['ci_family8'] = np.quantile(means, [.003125, .996875]).tolist()
    return result


def signal_diagnostic(case, score):
    event_index = {e: i for i, e in enumerate(case['events'])}
    gs = np.asarray(score['context_gradients'])
    gradient = np.asarray(score['gradient'])
    rows = []
    for budget in case['budgets']:
        pool = {}
        for reps in budget['methods'].values():
            for rep in reps:
                key = tuple(rep['deleted'])
                if key in pool:
                    assert pool[key] == rep['absolute_change']
                pool[key] = rep['absolute_change']
        memberships = np.zeros((len(pool), len(event_index)))
        for row, key in enumerate(pool):
            memberships[row, [event_index[e] for e in key]] = 1
        actual = np.array(list(pool.values()))
        predicted = {
            'full_agop': np.sqrt(np.mean((gs @ memberships.T) ** 2, axis=1)),
            'agop_diagonal': np.sqrt(np.maximum(0., (gs ** 2).mean(1) @ memberships.T)),
            'mean_abs_gradient': abs(gs).mean(1) @ memberships.T,
            'gradient_joint': abs(gradient @ memberships.T)[None, :],
        }
        correlations = {}
        for name, estimates in predicted.items():
            reps = [float(spearmanr(values, actual).statistic) for values in estimates]
            correlations[name] = {'repetitions': [v if np.isfinite(v) else None for v in reps],
                                  'mean': float(np.mean(reps)) if np.isfinite(reps).all() else None}
        rows.append({'fraction': budget['fraction'], 'unique_sets': len(pool), 'correlations': correlations})
    return {'event_id': case['event_id'], 'budgets': rows}


def analyze():
    check_selections()
    settings = {}
    for setting, source in PATHS.items():
        out = HERE / setting
        audit_result = read(out / 'audit.json')
        assert audit_result['passed'] and audit_result['evaluation_sha256'] == digest(out / 'evaluation.json')
        evaluation = read(out / 'evaluation.json')
        scores = read(source / 'scores.json')['cases']
        per_method = {name: {str(f): [] for f in FRACTIONS} for name in LABELS}
        diagnostics = []
        overlap = {str(f): [] for f in FRACTIONS}
        starts = []
        for case, score in zip(evaluation['cases'], scores, strict=True):
            assert case['event_id'] == score['event_id']
            diagnostics.append(signal_diagnostic(case, score))
            for budget in case['budgets']:
                for name, reps in budget['methods'].items():
                    per_method[name][str(budget['fraction'])].append(float(np.mean([r['absolute_change'] for r in reps])))
                for full, diagonal in zip(budget['methods']['full_agop'], budget['methods']['agop_diagonal'], strict=True):
                    overlap[str(budget['fraction'])].append(len(set(full['deleted']) & set(diagonal['deleted'])) / budget['count'])
                    starts.extend(full['starts'].values())
        contrasts = {}
        full_values = np.array(per_method['full_agop']['0.25'])
        for name in LABELS:
            if name != 'full_agop':
                contrasts[name] = bootstrap(full_values - np.array(per_method[name]['0.25']),
                                             primary=name in ('agop_diagonal', 'recent'))
        signal_summary = {}
        for f_index, fraction in enumerate(FRACTIONS):
            signal_summary[str(fraction)] = {}
            for name in ('full_agop', 'agop_diagonal', 'mean_abs_gradient', 'gradient_joint'):
                values = [d['budgets'][f_index]['correlations'][name]['mean'] for d in diagnostics]
                signal_summary[str(fraction)][name] = {
                    'mean_spearman': float(np.mean(values)) if all(v is not None for v in values) else None,
                    'undefined_queries': sum(v is None for v in values), 'per_query': values}
        settings[setting] = {
            'query_ids': [r['event_id'] for r in evaluation['cases']],
            'methods': {name: {'mean_absolute_change': {f: float(np.mean(v)) for f, v in budgets.items()},
                               'per_query': budgets} for name, budgets in per_method.items()},
            'full_minus_at_25pct': contrasts, 'signal_diagnostic': signal_summary,
            'full_vs_diagonal_overlap': {f: float(np.mean(v)) for f, v in overlap.items()},
            'optimizer': {'starts': len(starts), 'nonlocal_at_cap': sum(not s['locally_optimal'] for s in starts),
                          'maximum_remaining_gain': max(s['remaining_gain'] for s in starts)},
            'new_native_calls': evaluation['new_native_calls'], 'audit': audit_result,
            'tgn_corrected_gradient_cache': setting.endswith('_tgn'),
            'evaluation_sha256': digest(out / 'evaluation.json'),
        }
        write(out / 'signal_diagnostic.json', {'cases': diagnostics})
    write(HERE / 'RESULTS.json', {'settings': settings, 'primary_fraction': .25,
          'primary_metric': 'equal-query mean absolute native joint-removal logit change',
          'plan_sha256': digest(HERE / 'plan.json'), 'new_backwards': 0})
    with (HERE / 'full_table.csv').open('x', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['setting', 'method', 'delete_10pct', 'delete_25pct', 'delete_50pct'])
        for setting, row in settings.items():
            for name, label in LABELS.items():
                writer.writerow([setting, label, *[row['methods'][name]['mean_absolute_change'][str(f)] for f in FRACTIONS]])
    print(json.dumps({k: {'means25': {n: v['mean_absolute_change']['0.25'] for n, v in r['methods'].items()},
                         'contrasts': {n: r['full_minus_at_25pct'][n] for n in ('agop_diagonal', 'recent', 'gradient_joint')},
                         'signal25': {n: v['mean_spearman'] for n, v in r['signal_diagnostic']['0.25'].items()},
                         'optimizer': r['optimizer']} for k, r in settings.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'selections', 'evaluate', 'audit', 'analyze'])
    parser.add_argument('--setting', choices=list(PATHS))
    args = parser.parse_args()
    if args.action in ('evaluate', 'audit'):
        if args.setting is None:
            parser.error('--setting is required')
        globals()[args.action](args.setting)
    else:
        globals()[args.action]()
