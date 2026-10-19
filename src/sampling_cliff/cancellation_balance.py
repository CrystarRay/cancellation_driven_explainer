"""One prospective structural condition: endpoint-balanced physical history reuse."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess
import tarfile
import time

import numpy as np

from . import cancellation_condition as condition
from . import exact_cancellation as exact
from .data import load_config
from .gate_clock import capture_gate, plan_gate_case
from .history_prediction import _load
from .model import sha256_file
from .path_direction import top_score
from .selection import select_boundary_probes
from .tgat_why import _save

ROOT, BASE, RESULTS = exact.ROOT, exact.BASE, exact.RESULTS
RUN = BASE / 'runs/tgat_cancellation_balance'
PROTOCOL = BASE / 'PREREG_TGAT_CANCELLATION_BALANCE.md'
MODEL = RESULTS / 'tgat_cancellation_balance_models.json'
LOCK = RESULTS / 'tgat_cancellation_balance_lock.json'


def balance(paths):
    counts = [sum(p['group'] // 2 == side for p in paths) for side in (0, 1)]
    if sum(counts) != len(paths):
        raise ValueError('Unexpected physical packet group')
    names = [p['name'] for p in paths]
    if len(names) != len(set(names)):
        raise ValueError('Do not count a physical packet twice')
    return {'endpoint_counts': counts,
            'score': 2 * min(counts) / sum(counts) if sum(counts) else 0.}


def add_features(planned, models=None):
    for row in planned['events'].values():
        row['balance'] = balance(row['paths'])
        row['balance']['group'] = 'high' if row['balance']['score'] >= .5 else 'low'
        if models is not None:
            row['balance']['predictions'] = {
                name: condition.predict(model, row['control_features'], row['balance']['score'])
                for name, model in models.items()}
    return planned


def labeled_rows(plans, outcomes):
    cases = []
    if len(plans) != len(outcomes):
        raise ValueError('Plan/outcome length mismatch')
    for plan, actual in zip(plans, outcomes):
        if plan['probe']['target']['event_id'] != actual['target_event_id']:
            raise ValueError('Plan/outcome target mismatch')
        rows = []
        for event in plan['panel']:
            key = str(event)
            feature = plan['events'][key]
            if feature['eligible']:
                expected = balance(feature['paths'])
                if feature['balance']['score'] != expected['score']:
                    raise ValueError('Balance score changed')
                rows.append({'event_id': event, 'controls': feature['control_features'],
                             'score': expected['score'], 'group': feature['balance']['group'],
                             'label': actual['contexts']['old'][key]['physical']['qualified']})
        cases.append(rows)
    return cases


def development_paths(dataset):
    return [RESULTS / f'{dataset}_exact_cancellation_plans.json',
            RESULTS / f'{dataset}_exact_cancellation_outcomes.json']


def fit():
    if MODEL.exists():
        raise RuntimeError('Never overwrite balance models')
    cases, inputs, summaries = [], [], {}
    for dataset in ('wikipedia', 'reddit'):
        pp, yp = development_paths(dataset)
        plans, actual = json.loads(pp.read_text()), json.loads(yp.read_text())
        prepared = [add_features(p) for p in plans['cases']]
        rows = labeled_rows(prepared, actual['cases'])
        cases += rows
        inputs += [pp, yp]
        flat = [r for q in rows for r in q]
        summaries[dataset] = {
            'query_count': len(rows), 'eligible_events': len(flat),
            'positive_score_auc': condition.clustered_auc(rows, 'score'),
            'score_groups': {g: sum(any(r['group'] == g for r in q) for q in rows)
                             for g in ('low', 'high')}}
    models = {'baseline': condition.fit_logistic(cases, False),
              'with_balance': condition.fit_logistic(cases, True)}
    # Reuse the established optimizer, but label the actual fifth feature correctly.
    models['with_balance']['features'][-1] = 'endpoint_reuse_balance'
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'models': models,
              'development': summaries, 'protocol_sha256': sha256_file(PROTOCOL),
              'fit_source_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in
                                   (ROOT / 'src/sampling_cliff/cancellation_balance.py',
                                    ROOT / 'src/sampling_cliff/cancellation_condition.py')},
              'development_inputs_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs}}
    _save(MODEL, result)
    print(json.dumps({'balance_coefficient': models['with_balance']['coefficients'][-1],
                      'development': summaries}, indent=2))


def read_models():
    record = json.loads(MODEL.read_text())
    if record['protocol_sha256'] != sha256_file(PROTOCOL):
        raise RuntimeError('Balance protocol changed after development fit')
    for field in ('fit_source_sha256', 'development_inputs_sha256'):
        for relative, digest in record[field].items():
            if sha256_file(ROOT / relative) != digest:
                raise RuntimeError(f'Fitted input/source changed: {relative}')
    return record


def inventory(dataset):
    paths = sorted(set(BASE.glob(f'{dataset}_*selection.json')) |
                   set(RESULTS.glob(f'{dataset}_*.json')))
    return [p for p in paths if '_cancellation_balance_' not in p.name
            and not p.name.endswith('.progress.json')]


def prior_ids(paths):
    """Read query metadata only, never use old labels to choose new queries."""
    contexts, targets = set(), set()
    def query(row):
        if not isinstance(row, dict):
            return
        probe = row.get('probe', row)
        if 'context_node' in probe:
            contexts.add(int(probe['context_node']))
        target = probe.get('target', {})
        target_id = target.get('event_id') if isinstance(target, dict) else None
        target_id = probe.get('target_event_id', target_id)
        if target_id is not None:
            targets.add(int(target_id))
    for path in paths:
        source = json.loads(path.read_text())
        if not isinstance(source, dict):
            continue
        contexts.update(map(int, source.get('excluded_contexts', [])))
        targets.update(map(int, source.get('excluded_targets', [])))
        for key in ('selected', 'cases', 'case_rows', 'development', 'replication', 'holdout', 'probes'):
            rows = source.get(key, [])
            if isinstance(rows, list):
                for row in rows:
                    query(row)
    return contexts, targets


def source_hashes(dataset):
    config = load_config(ROOT / f'configs/{dataset}_full_panel.yaml')
    files = [*sorted((ROOT / 'src/sampling_cliff').glob('*.py')),
             *sorted((ROOT / 'tests').glob('*.py')), *sorted((ROOT / 'vendor').rglob('*.py')),
             PROTOCOL, RUN / 'idea_card.md', RUN / 'variant_spec.json', RUN / 'command.sh',
             RUN / 'audit.py', ROOT / f'configs/{dataset}_full_panel.yaml', MODEL]
    files += [ROOT / config['paths'][key] for key in ('events', 'node_features', 'edge_features', 'checkpoint')]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in files}


def prepare(dataset):
    models = read_models()
    output = RESULTS / f'{dataset}_cancellation_balance_features.json'
    selection = RESULTS / f'{dataset}_cancellation_balance_selection.json'
    if output.exists() or selection.exists():
        raise RuntimeError('Never overwrite balance selection/features')
    paths = inventory(dataset)
    contexts, targets = prior_ids(paths)
    config, data, frozen = _load(dataset)
    probes, manifest = select_boundary_probes(data.events, frozen.neighbor_finder, dataset=dataset,
        seed=int(config['seed']), test_start_ratio=.85, target_count=len(data.events), k=10)
    chosen = [p for p in probes if p.context_node not in contexts and p.target.event_id not in targets][:100]
    if len(chosen) != 100:
        raise RuntimeError(f'Need100 unused contexts, found{len(chosen)}; no alternate selection')
    _save(selection, {'dataset': dataset, 'method': manifest['method'], 'seed': config['seed'],
        'probes': [p.to_dict() for p in chosen], 'excluded_contexts': sorted(contexts),
        'excluded_targets': sorted(targets),
        'inventory_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}})
    result = {'dataset': dataset, 'cases': [], 'model_sha256': sha256_file(MODEL),
              'created_at': datetime.now(timezone.utc).isoformat()}
    started = time.monotonic()
    for index, probe in enumerate(chosen):
        sampler = plan_gate_case(frozen, probe)
        plan = exact.plan_case(frozen, data.events, probe, sampler['windows'], sampler['panel'])
        plan['sampler_baseline_errors'] = sampler['errors']
        result['cases'].append(add_features(plan, models['models']))
        if (index + 1) % 10 == 0:
            print(json.dumps({'stage': 'balance_prepare', 'dataset': dataset, 'completed': index + 1,
                              'seconds': time.monotonic() - started}), flush=True)
    result['provenance'] = source_hashes(dataset)
    result['selection_sha256'] = sha256_file(selection)
    result['elapsed_seconds'] = time.monotonic() - started
    _save(output, result)
    with tarfile.open(str(output) + '.sources.tar.gz', 'w:gz') as archive:
        for relative in result['provenance']:
            p = ROOT / relative
            if p.suffix not in ('.npy', '.csv', '.pth'):
                archive.add(p, arcname=relative)


def verify_features(dataset):
    features = RESULTS / f'{dataset}_cancellation_balance_features.json'
    source = json.loads(features.read_text())
    if source['model_sha256'] != sha256_file(MODEL):
        raise RuntimeError('Balance models changed')
    for relative, digest in source['provenance'].items():
        if sha256_file(ROOT / relative) != digest:
            raise RuntimeError(f'Balance source/asset changed: {relative}')
    path = RESULTS / f'{dataset}_cancellation_balance_selection.json'
    if sha256_file(path) != source['selection_sha256']:
        raise RuntimeError('Balance selection changed')
    selection = json.loads(path.read_text())
    for relative, digest in selection['inventory_sha256'].items():
        if sha256_file(ROOT / relative) != digest:
            raise RuntimeError(f'Prior artifact changed: {relative}')
    return source


def lock():
    if LOCK.exists():
        raise RuntimeError('Never overwrite global balance prediction lock')
    read_models()
    result = {'created_at': datetime.now(timezone.utc).isoformat(),
              'protocol_sha256': sha256_file(PROTOCOL), 'model_sha256': sha256_file(MODEL),
              'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'git_branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip(),
              'datasets': {}}
    for dataset in ('wikipedia', 'reddit'):
        source = verify_features(dataset)
        if len(source['cases']) != 100:
            raise RuntimeError('Incomplete100-case features')
        result['datasets'][dataset] = {'features_sha256': sha256_file(
            RESULTS / f'{dataset}_cancellation_balance_features.json'), 'case_count': 100}
    _save(LOCK, result)
    print(json.dumps(result, indent=2))


def evaluate(dataset, smoke=False):
    locked = json.loads(LOCK.read_text())
    if sha256_file(PROTOCOL) != locked['protocol_sha256'] or sha256_file(MODEL) != locked['model_sha256']:
        raise RuntimeError('Protocol/models changed after lock')
    path = RESULTS / f'{dataset}_cancellation_balance_features.json'
    if sha256_file(path) != locked['datasets'][dataset]['features_sha256']:
        raise RuntimeError('Features changed after lock')
    source = verify_features(dataset)
    output = RESULTS / f'{dataset}_cancellation_balance_{"smoke2" if smoke else "outcomes"}.json'
    if output.exists():
        raise RuntimeError('Never overwrite balance outcomes')
    _, _, frozen = _load(dataset)
    result = {'dataset': dataset, 'lock_sha256': sha256_file(LOCK), 'cases': [],
              'started_at': datetime.now(timezone.utc).isoformat()}
    started = time.monotonic()
    for index, plan in enumerate(source['cases'][:2] if smoke else source['cases']):
        probe = exact._probe(plan['probe'])
        prior = {'full': {}, 'frozen': {}}
        for gate, windows in enumerate(plan['windows']):
            baseline = capture_gate(frozen, probe, windows, probe.crossing_outside_time)
            key = f'g{gate}/crossing_outside'
            prior['full'][key], prior['frozen'][key] = {}, {}
            for event in plan['panel']:
                masked = capture_gate(frozen, probe, windows, probe.crossing_outside_time, event)
                prior['full'][key][str(event)] = baseline['logit'] - masked['logit']
                prior['frozen'][key][str(event)] = baseline['logit'] - top_score(frozen, baseline, event)[0]
        actual = exact.evaluate_case(frozen, plan, prior)
        actual['native_profiles'] = prior
        result['cases'].append(actual)
        if (index + 1) % 10 == 0:
            print(json.dumps({'stage': 'balance_outcomes', 'dataset': dataset, 'completed': index + 1,
                              'seconds': time.monotonic() - started}), flush=True)
            _save(str(output) + '.progress.json', result)
    result['elapsed_seconds'] = time.monotonic() - started
    _save(output, result)


def summarize(features, outcomes, models):
    cases = labeled_rows(features['cases'], outcomes['cases'])
    errors = {name: [] for name in models}
    group_rates = {'low': [], 'high': []}
    score_counts = {}
    for planned, rows in zip(features['cases'], cases):
        for row in rows:
            stored = planned['events'][str(row['event_id'])]['balance']
            row.update(stored['predictions'])
            score_counts[str(row['score'])] = score_counts.get(str(row['score']), 0) + 1
        if rows:
            for name in models:
                errors[name].append(float(np.mean([(r[name] - r['label']) ** 2 for r in rows])))
        for group in group_rates:
            labels = [r['label'] for r in rows if r['group'] == group]
            if labels:
                group_rates[group].append(float(np.mean(labels)))
    auc = {key: condition.clustered_auc(cases, key) for key in ('score', *models)}
    improvement = exact.rate_record([a - b for a, b in zip(errors['baseline'], errors['with_balance'])])
    causal = exact.summarize(features, outcomes)
    coefficient = models['with_balance']['coefficients'][-1]
    gate = bool(causal['causal_existence_gate'] and min(map(len, group_rates.values())) >= 20
                and auc['score']['auc'] is not None and auc['score']['auc'] >= .65
                and auc['score']['cluster_bootstrap_95_interval'][0] > .5
                and improvement['bootstrap_95_interval'] is not None
                and improvement['bootstrap_95_interval'][0] > 0 and coefficient > 0)
    return {'condition_gate': gate, 'exact_cancellation': causal, 'auc': auc,
            'brier': {key: exact.rate_record(value) for key, value in errors.items()},
            'brier_improvement': improvement, 'balance_coefficient': coefficient,
            'groups': {key: exact.rate_record(value) for key, value in group_rates.items()},
            'score_event_counts': score_counts}


def analyze():
    model = read_models()
    result = {'datasets': {}, 'lock_sha256': sha256_file(LOCK)}
    for dataset in ('wikipedia', 'reddit'):
        features = verify_features(dataset)
        output = RESULTS / f'{dataset}_cancellation_balance_outcomes.json'
        outcomes = json.loads(output.read_text())
        smoke = json.loads((RESULTS / f'{dataset}_cancellation_balance_smoke2.json').read_text())
        if smoke['cases'] != outcomes['cases'][:2]:
            raise RuntimeError('Smoke/full balance cases differ')
        result['datasets'][dataset] = summarize(features, outcomes, model['models'])
        result['datasets'][dataset].update(outcomes_sha256=sha256_file(output), smoke_exact_repeat=True)
    result['replicated_condition'] = all(r['condition_gate'] for r in result['datasets'].values())
    _save(RESULTS / 'tgat_cancellation_balance_analysis.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('fit', 'prepare', 'lock', 'evaluate', 'analyze'))
    parser.add_argument('--dataset', choices=('wikipedia', 'reddit'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.stage == 'fit': fit()
    elif args.stage == 'prepare': prepare(args.dataset)
    elif args.stage == 'lock': lock()
    elif args.stage == 'evaluate': evaluate(args.dataset, args.smoke)
    else: analyze()


if __name__ == '__main__':
    main()
