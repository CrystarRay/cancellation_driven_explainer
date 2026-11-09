import argparse
import itertools
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch

import native_protocol as p
from native_search import iterate, space


def events_for(mask, events):
    return [e for i, e in enumerate(events) if mask & (1 << i)]


def kl(reference, selected):
    probability = float(torch.sigmoid(torch.tensor(reference, dtype=torch.float64)))
    return np.maximum(0., np.logaddexp(0., selected) - np.logaddexp(0., reference)
                      - probability * (selected - reference))


def expected_panel(errors, divergences, budget):
    n = len(errors)
    k = min(int(budget), n)
    order = np.argsort(errors, kind='stable')
    weights = np.array([math.comb(n - r - 1, k - 1) / math.comb(n, k)
                        for r in range(n - k + 1)])
    assert abs(weights.sum() - 1) < 1e-10
    return dict(probability_error=float(weights @ errors[order[:len(weights)]]),
                kl=float(weights @ divergences[order[:len(weights)]]))


def verify(output):
    for filename, digest in p.read(output / 'MANIFEST.json')['files'].items():
        assert p.sha(Path(filename)) == digest, filename


def manifest(output):
    paths = [p.HERE / n for n in ('native_protocol.py', 'native_search.py', 'run_native.py', 'PROTOCOL.md')]
    paths += [p.BASE / 'run.py', p.BASE / 'search.py', Path(p.f.__file__), Path(p.native.__file__),
              p.f.PARENT / 'frozen_model.pth', p.f.SOURCE / 'explain_link_prediction.py',
              p.f.SOURCE / 'configs/explain_link_prediction_wikipedia.json']
    for folder in ('model', 'modules', 'utils'):
        paths += sorted((p.f.SOURCE / folder).glob('*.py'))
    paths += [p.f.PARENT / 'data' / n for n in ('ml_wikipedia.csv', 'ml_wikipedia.npy', 'ml_wikipedia_node.npy')]
    p.save(output / 'MANIFEST.json', dict(files={str(path): p.sha(path) for path in paths},
                                         torch=torch.__version__, numpy=np.__version__,
                                         solver='exhaustive exact same native objective; MOSEK unavailable',
                                         total_batch=100, explain_epoch=0, target_count=20, keep=3,
                                         full_train_neighbor_finder=True, all_native_candidates=True))


def compare(output, limit=None):
    verify(output)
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
            replay = p.NativeReplay(p.f, host, case, probability, target_dir / name)
            records = iterate(replay, reference, indices, masks, refresh=refresh)
            selections[name] = records
            costs[name] = replay.finish()
            for r in records:
                chosen_logits[r['best_mask']] = float(replay.state(r['best_mask'])['logit'][0])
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
                assert abs(official[r['best_mask']]['probability_error'] - r['best_error']) < 1e-9
                row(f"{name}_r{r['round']}", official[r['best_mask']], events=events_for(r['best_mask'], case['events']),
                    search_replays=r['search_replays'], total_replays=r['unique_native_replays'],
                    gradients=r['gradient_evaluations'], seconds=r['seconds'])
            last = selections[name][-1]
            row(name + '_final', official[last['best_mask']], events=events_for(last['best_mask'], case['events']),
                search_replays=last['search_replays'], total_replays=last['unique_native_replays'],
                gradients=last['gradient_evaluations'], seconds=last['seconds'])
        # Random controls never feed their outcomes into either selector.
        budget = max(r['unique_native_replays'] for name in ('refit', 'frozen') for r in selections[name])
        panel_size = min(len(masks), max(512, budget))
        rng = np.random.default_rng(2026110803 + int(case['id']))
        panel = rng.choice(len(masks), panel_size, replace=False)
        random_replay = p.NativeReplay(p.f, host, case, probability, target_dir / 'random')
        errors, divergences, logits = [], [], []
        helpers, _ = p.source_parts(output)
        for j, index in enumerate(panel):
            z = float(random_replay.state(masks[index])['logit'][0])
            errors.append(abs(float(torch.sigmoid(torch.tensor(z, dtype=torch.float64))) - probability))
            # Native reported KL uses probability clipping at 1e-12.
            divergences.append(helpers['kl_divergence'](helpers['binary_prob_vector'](probability),
                                                      helpers['binary_prob_vector'](float(torch.sigmoid(torch.tensor(z, dtype=torch.float64))))))
            logits.append(z)
        errors, divergences = np.array(errors), np.array(divergences)
        np.savez_compressed(target_dir / 'random_panel.npz', indices=panel, logits=logits,
                            errors=errors, kl=divergences)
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
            error = abs(check['probability_error'] - errors[j])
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
                              native=official[mem_mask]['probability_error'],
                              refit=selections['refit'][-1]['best_error'],
                              frozen=selections['frozen'][-1]['best_error'],
                              random8=expected_panel(errors, divergences, 8)['probability_error'],
                              seconds=time.perf_counter() - started)), flush=True)
        del random_replay
    verify(output)
    p.save(output / 'COMPLETE.json', dict(cases=len(cases), seconds=time.perf_counter() - started,
                                         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                         all_native_evaluations_pass=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'compare'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    torch.set_num_threads(1)
    if args.phase == 'prepare':
        output.mkdir(parents=True, exist_ok=False)
        manifest(output)
        p.prepare(output)
        verify(output)
    else:
        compare(output, args.limit)


if __name__ == '__main__':
    main()
