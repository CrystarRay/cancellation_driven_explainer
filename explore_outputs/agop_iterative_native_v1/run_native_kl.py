import argparse
import itertools
import json
import math
from pathlib import Path
import resource
import time
import shutil

import numpy as np
import torch

import native_protocol as p
from native_search import iterate, space
from replay_kl import CachedKLReplay, native_kl
from run_native import verify as verify_previous


def events_for(mask, events):
    return [e for i, e in enumerate(events) if mask & (1 << i)]


def kl(reference, selected):
    probability = float(torch.sigmoid(torch.tensor(reference, dtype=torch.float64)))
    return np.maximum(0., np.logaddexp(0., selected) - np.logaddexp(0., reference)
                      - probability * (selected - reference))


def expected_panel(errors, divergences, budget):
    n = len(errors)
    k = min(int(budget), n)
    order = np.argsort(divergences, kind='stable')
    weights = np.array([math.comb(n - r - 1, k - 1) / math.comb(n, k)
                        for r in range(n - k + 1)])
    assert abs(weights.sum() - 1) < 1e-10
    return dict(probability_error=float(weights @ errors[order[:len(weights)]]),
                kl=float(weights @ divergences[order[:len(weights)]]))


def verify(output):
    for filename, digest in p.read(output / 'MANIFEST.json')['files'].items():
        assert p.sha(Path(filename)) == digest, filename


def prepare(output, previous):
    verify_previous(previous)
    output.mkdir(parents=True, exist_ok=False)
    paths = [p.HERE / n for n in ('run_native_kl.py', 'replay_kl.py', 'PROTOCOL_KL.md')]
    paths += [previous / 'MANIFEST.json', previous / 'CASES.json', previous / 'PREPARE.json']
    paths += sorted((previous / 'native').glob('*.json'))
    paths += sorted((previous / 'comparison').glob('*/random_panel.npz'))
    paths += sorted((previous / 'comparison').glob('*/*/replayed_features.npz'))
    files = dict(p.read(previous / 'MANIFEST.json')['files'])
    files.update({str(path): p.sha(path) for path in paths})
    p.save(output / 'MANIFEST.json', dict(files=files, previous=str(previous),
        primary_metric='native KL(original || selected)', acceptance_metric='native KL',
        random_best_by='native KL', reused_actual_replay_cache=True,
        total_budget_counts_cached_required_histories=True, torch=torch.__version__, numpy=np.__version__))
    for name in ('CASES.json', 'PREPARE.json'):
        shutil.copyfile(previous / name, output / name)
    shutil.copytree(previous / 'native', output / 'native')
    verify(output)


def compare(output, limit=None):
    verify(output)
    previous = Path(p.read(output / 'MANIFEST.json')['previous'])
    helpers, _ = p.source_parts(output)
    full, _, _, train, _, _ = p.load_data()
    host = p.make_host(train, full)
    cases = p.read(output / 'CASES.json')
    if limit:
        cases = cases[:limit]
    rows, audits = [], []
    started = time.perf_counter()
    for case in cases:
        case_started = time.perf_counter()
        target_dir = output / 'comparison' / case['id']
        target_dir.mkdir(parents=True, exist_ok=False)
        native = p.read(output / 'native' / f"{case['id']}.json")
        reference = float(native['logit'])
        probability = float(torch.sigmoid(torch.tensor(reference, dtype=torch.float64)))
        indices, masks = space(len(case['events']), case['keep'])
        contributions = np.array([native['contributions'][str(e)] for e in case['events']])
        subset_logits = contributions[indices].sum(axis=1)
        objectives = kl(reference, subset_logits)
        best = int(np.argmin(objectives))
        # Independent direct expression of the original CVXPY objective.
        original_objective = probability * reference - probability * subset_logits + np.logaddexp(0., subset_logits) - np.logaddexp(0., reference)
        assert abs(original_objective[best] - original_objective.min()) < 1e-10
        mem_mask = masks[best]
        selections = dict(memexplainer=dict(mask=mem_mask, events=events_for(mem_mask, case['events']),
                                            objective=float(objectives[best]), enumerated_subsets=len(masks)))
        costs = {}
        chosen_logits = {}
        for name, refresh in [('refit', True), ('frozen', False)]:
            replay = CachedKLReplay(p.f, host, case, probability, target_dir / name,
                                    previous=previous / 'comparison' / case['id'], helpers=helpers)
            records = iterate(replay, reference, indices, masks, refresh=refresh)
            selections[name] = records
            costs[name] = replay.finish()
            for r in records:
                chosen_logits[r['best_mask']] = replay.logit(r['best_mask'])
            del replay
        p.save(target_dir / 'SELECTIONS.json', selections)
        seal = p.sha(target_dir / 'SELECTIONS.json')
        # Independent literal official evaluator for all retained method winners.
        official = {}
        for mask in sorted(set(chosen_logits) | {mem_mask}):
            result = p.official_evaluate(host, train, case, events_for(mask, case['events']), probability, output)
            official[mask] = result
            if mask in chosen_logits:
                expected_probability = float(torch.sigmoid(torch.tensor(chosen_logits[mask], dtype=torch.float64)))
                assert abs(expected_probability - result['probability']) < 1e-9, (case['id'], mask, result, expected_probability)
        common = dict(case=case['id'], source=case['source'], candidates=len(case['events']), keep=case['keep'],
                      possible_subsets=len(masks), original_logit=reference, original_probability=probability)
        def row(method, result, **extra):
            rows.append(dict(common, method=method, **result, **extra))
        row('memexplainer_native', official[mem_mask], events=events_for(mem_mask, case['events']))
        for name in ('refit', 'frozen'):
            for r in selections[name]:
                assert abs(official[r['best_mask']]['kl'] - r['best_error']) < 1e-9
                row(f"{name}_r{r['round']}", official[r['best_mask']], events=events_for(r['best_mask'], case['events']),
                    search_replays=r['search_replays'], total_replays=r['unique_native_replays'],
                    gradients=r['gradient_evaluations'], seconds=r['seconds'])
            last = selections[name][-1]
            row(name + '_final', official[last['best_mask']], events=events_for(last['best_mask'], case['events']),
                search_replays=last['search_replays'], total_replays=last['unique_native_replays'],
                gradients=last['gradient_evaluations'], seconds=last['seconds'])
        # Random controls never feed their outcomes into either selector.
        budget = max(r['unique_native_replays'] for name in ('refit', 'frozen') for r in selections[name])
        panel_path = previous / 'comparison' / case['id'] / 'random_panel.npz'
        with np.load(panel_path) as data:
            panel, logits = data['indices'], data['logits']
            errors, divergences = data['errors'], data['kl']
        panel_size = len(panel)
        assert panel_size >= min(len(masks), max(512, budget))
        np.testing.assert_allclose(divergences, [native_kl(helpers, probability, z) for z in logits], atol=1e-12)
        shutil.copyfile(panel_path, target_dir / 'random_panel.npz')
        row('random8', expected_panel(errors, divergences, 8), panel_size=panel_size,
            exact_full_pool=panel_size == len(masks))
        for name in ('refit', 'frozen'):
            for r in selections[name]:
                for label, count in [('search', r['search_replays']), ('total', r['unique_native_replays'])]:
                    row(f"random_{name}_r{r['round']}_{label}", expected_panel(errors, divergences, count),
                        budget=count, panel_size=panel_size, exact_full_pool=panel_size == len(masks))
            last = selections[name][-1]
            for label, count in [('search', last['search_replays']), ('total', last['unique_native_replays'])]:
                row(f'random_{name}_final_{label}', expected_panel(errors, divergences, count),
                    budget=count, panel_size=panel_size, exact_full_pool=panel_size == len(masks))
        # Qualify random's fast capture against the same original evaluator.
        random_checks = []
        for j in range(min(2, panel_size)):
            check = p.official_evaluate(host, train, case, events_for(masks[panel[j]], case['events']), probability, output)
            error = max(abs(check['probability_error'] - errors[j]), abs(check['kl'] - divergences[j]))
            assert error < 1e-9
            random_checks.append(error)
        assert p.sha(target_dir / 'SELECTIONS.json') == seal
        audit = dict(case=case['id'], selections_sha256=seal, costs=costs,
                     literal_native_evaluation=official, random_native_errors=random_checks,
                     exhaustive_solver_objective_error=float(original_objective[best] - original_objective.min()),
                     seconds=time.perf_counter() - case_started)
        audits.append(audit)
        p.save(output / 'RESULTS.json', rows)
        p.save(output / 'AUDIT.json', audits)
        print(json.dumps(dict(stage='compare', case=case['id'], candidates=len(case['events']),
                              native=official[mem_mask]['kl'],
                              refit=selections['refit'][-1]['best_error'],
                              frozen=selections['frozen'][-1]['best_error'],
                              random8=expected_panel(errors, divergences, 8)['kl'],
                              seconds=time.perf_counter() - started)), flush=True)
    verify(output)
    p.save(output / 'COMPLETE.json', dict(cases=len(cases), seconds=time.perf_counter() - started,
                                         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                         all_native_evaluations_pass=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'compare'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--previous', type=Path, default=p.HERE / 'runs/native20')
    args = parser.parse_args()
    output = args.output.resolve()
    torch.set_num_threads(1)
    if args.phase == 'prepare':
        prepare(output, args.previous.resolve())
    else:
        compare(output, args.limit)


if __name__ == '__main__':
    main()
