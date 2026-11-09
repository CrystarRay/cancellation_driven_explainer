"""Audit saved proposals and report every fixed comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from search import choices, local_predictions, proposals, surrogate_scores


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def paired(left, right):
    # Positive gain means lower probability error for left.
    delta = np.asarray(right) - np.asarray(left)
    rng = np.random.default_rng(2026110802)
    boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
    return dict(gain=float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist(),
                wins=int(np.sum(delta > 1e-10)), ties=int(np.sum(abs(delta) <= 1e-10)),
                losses=int(np.sum(delta < -1e-10)))


def metric_cosine(g, h):
    # Frobenius cosine of full feature AGOPs using their exact factors.
    numerator = float(np.sum((g @ h.T) ** 2))
    denominator = float(np.sqrt(np.sum((g @ g.T) ** 2) * np.sum((h @ h.T) ** 2)))
    return numerator / denominator if denominator else None


def audit(output):
    manifest = read(output / 'MANIFEST.json')
    for filename, digest in manifest['files'].items():
        assert sha(Path(filename)) == digest, filename
    saved_audits = {a['case']: a for a in read(output / 'AUDIT.json')}
    masks = choices(8, 3)
    geometry = []
    checked = 0
    for case in manifest['cases']:
        selections_path = output / str(case['id']) / 'SELECTIONS.json'
        assert sha(selections_path) == saved_audits[case['id']]['selections_sha256']
        selections = read(selections_path)
        for method in ('refit', 'frozen'):
            with np.load(output / str(case['id']) / method / 'replayed_features.npz') as data:
                features = dict(zip(data['masks'], data['X']))
                logits = dict(zip(data['masks'], data['logits']))
            previous_error = float('inf')
            visited = set()
            initial_g = None
            all_errors = {}
            # The full-history target is an immutable, separately recorded input.
            target_path = next(Path(p) for p in manifest['files']
                               if p.endswith('/native/' + case['id'] + '.json'))
            reference = float(read(target_path)['logit'])
            pref = 1 / (1 + np.exp(-reference))
            for r in selections[method]:
                path = Path(r['factors'])
                assert sha(path) == r['factors_sha256']
                with np.load(path) as fit:
                    x, y, g = fit['X'], fit['Y'], fit['G']
                assert x.shape == g.shape == (5, 1720)
                assert np.isfinite(g).all()
                contexts = r['fit_contexts']
                np.testing.assert_allclose(x, np.stack([features[m] for m in contexts]), atol=1e-12)
                np.testing.assert_allclose(y, [logits[m] for m in contexts], atol=1e-9)
                predicted = local_predictions(r['center'], masks, 8, features.__getitem__)
                computed = surrogate_scores(predicted, (x, y, g), reference)
                recorded = np.array([r['scores'][str(m)] for m in masks])
                np.testing.assert_allclose(computed, recorded, atol=1e-10, rtol=1e-10)
                scores = dict(zip(masks, computed))
                assert proposals(scores, masks, 8, visited) == r['probes']
                assert not visited.intersection(r['probes'])
                visited.update(r['probes'])
                for mask in r['probes']:
                    error = abs(1 / (1 + np.exp(-logits[mask])) - pref)
                    assert abs(error - r['errors'][str(mask)]) < 1e-10
                    all_errors[mask] = error
                assert abs(min(all_errors.values()) - r['best_error']) < 1e-10
                assert r['best_error'] <= previous_error
                previous_error = r['best_error']
                assert r['best_mask'].bit_count() == 3
                if initial_g is None:
                    initial_g = g.copy()
                if method == 'frozen':
                    np.testing.assert_array_equal(initial_g, g)
                geometry.append(dict(case=case['id'], method=method, round=r['round'],
                                     center=r['center'], cosine_to_initial=metric_cosine(g, initial_g)))
                checked += 1
    save(output / 'INDEPENDENT_AUDIT.json', dict(passed=True, rounds_checked=checked,
                                                metric_changes=geometry))
    return geometry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    complete = read(output / 'COMPLETE.json')
    geometry = audit(output)
    rows = read(output / 'RESULTS.json')
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with (output / 'per_case.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    methods = ['agop_initial', 'refit_r1', 'refit_r2', 'refit_r3', 'refit_r4',
               'frozen_r4', 'memexplainer', 'memexplainer_replay8', 'random8', 'oracle']
    summaries, comparisons = {}, {}
    for split in ('dev', 'validation', 'all'):
        selected = [r for r in rows if split == 'all' or r['split'] == split]
        values = {m: sorted([r for r in selected if r['method'] == m], key=lambda r: r['case'])
                  for m in methods}
        if not values['refit_r4']:
            continue
        summaries[split] = {m: float(np.mean([r['probability_error'] for r in records]))
                            for m, records in values.items()}
        target = [r['probability_error'] for r in values['refit_r4']]
        comparisons[split] = {m: paired(target, [r['probability_error'] for r in values[m]])
                              for m in ('refit_r1', 'frozen_r4', 'memexplainer', 'memexplainer_replay8', 'random8')}
        for key in ('random_search_matched', 'random_total_matched'):
            control = [r[key] for r in values['refit_r4']]
            summaries[split][key] = float(np.mean(control))
            comparisons[split][key] = paired(target, control)
    save(output / 'SUMMARY.json', summaries)
    save(output / 'PAIRED.json', comparisons)
    names = {'agop_initial': 'AGOP initial subset', 'refit_r1': 'Original AGOP +8 (round 1)',
             'refit_r2': 'Refitted AGOP, round 2', 'refit_r3': 'Refitted AGOP, round 3',
             'refit_r4': 'Refitted AGOP, round 4', 'frozen_r4': 'Frozen AGOP, round 4',
             'memexplainer': 'MemExplainer, restricted pool',
             'memexplainer_replay8': 'MemExplainer +8', 'random8': 'Random8 (expected best)',
             'oracle': 'Exhaustive keep3 oracle', 'random_search_matched': 'Random, matched selection probes',
             'random_total_matched': 'Random, matched total replay calls'}
    lines = ['# Iterative pre-encoder/logit AGOP: 18-case pilot', '',
             'Lower absolute probability error is better. All error columns below are percentage points.', '',
             '| Method | Development (9) | Previously inspected validation (9) | All (18) |',
             '| --- | ---: | ---: | ---: |']
    for m in methods + ['random_search_matched', 'random_total_matched']:
        lines.append('| ' + names[m] + ' | ' + ' | '.join(
            f"{100 * summaries[s][m]:.3f}" if s in summaries else '—'
            for s in ('dev', 'validation', 'all')) + ' |')
    lines += ['', '## Does refitting add value?', '',
              'Paired gain = comparator error − refitted round-4 error; positive favors refitting.',
              'Intervals resample queries and are descriptive, not independent-data confirmation.', '',
              '| Comparator | All-case gain (pp) | Paired 95% interval | Wins / ties / losses |',
              '| --- | ---: | --- | --- |']
    for method, p in comparisons['all'].items():
        lines.append(f"| {names[method]} | {100*p['gain']:+.3f} | "
                     f"[{100*p['ci95'][0]:+.3f}, {100*p['ci95'][1]:+.3f}] | "
                     f"{p['wins']} / {p['ties']} / {p['losses']} |")
    lines += ['', '## Compute and implementation', '',
              '| Method | Mean selection probes | Mean total unique native replays | Mean gradients | Mean seconds |',
              '| --- | ---: | ---: | ---: | ---: |']
    for m in ('refit_r1', 'refit_r2', 'refit_r3', 'refit_r4', 'frozen_r4'):
        records = [r for r in rows if r['method'] == m]
        lines.append('| ' + names[m] + ' | ' + ' | '.join(
            f"{np.mean([r[k] for r in records]):.2f}"
            for k in ('search_replays', 'total_replays', 'gradient_evaluations', 'seconds')) + ' |')
    changed = [r['cosine_to_initial'] for r in geometry if r['method'] == 'refit' and r['round'] > 1]
    lines += ['', f"Full-run wall time: {complete['seconds']:.1f}s; peak RSS: {complete['max_rss_kib']/1024:.1f} MiB.", '',
              f"Later refitted metrics' Frobenius cosine to the initial AGOP: mean {np.mean(changed):.4f}, minimum {min(changed):.4f}.", '',
              'Round one reproduces every saved parent score and proposal. Each new center uses native '
              'replay to recapture pre-encoder features, rebuild removal/reinsertion feature differences, '
              'and recompute logit gradients. The original full-history target is fixed. All methods keep '
              'three of the same eight events. Full feature AGOP factors are saved in each round NPZ.', '',
              'The frozen control refreshes the local feature mapping but retains the original gradient '
              'contexts/tangents. Both iterative methods use at most eight new selection probes per round '
              'and retain the best actual outcome. Thus non-increasing error within a method is guaranteed '
              'by acceptance and is not itself evidence that its surrogate improves.', '',
              'Random8 is the exact expected minimum over eight uniformly sampled distinct subsets. '
              'Matched-random controls use each case’s actual probe or total replay count, capped at 56 '
              'possible keep3 subsets. Mapping/gradient-context replays count toward total cost; backward '
              'and derivative-audit work remain additional costs. Per-method times include numerical '
              'qualification and factor saving, exclude host construction and prior attribution generation, '
              'and are not optimized-runtime claims.', '',
              '## Audit and scope', '',
              '- All native-cut parity, directional finite differences, original-round reproduction, '
              'independent selected-history replays, source hashes, saved-feature rescoring and '
              'best-incumbent checks passed.',
              '- Selectors do not open exhaustive outcomes. Selections are hashed before that cache is '
              'opened for random/oracle calculations and replay verification.',
              '- MemExplainer uses the original native contributions restricted to this fixed pool and '
              'the original signed-contribution subset objective. Its +8 control receives the original '
              'eight replay proposals. Neither baseline is an unrestricted new MemExplainer run.',
              '- The 18 queries, single checkpoint and three overlapping historical cutoffs have already '
              'been studied. The old validation label is retained for provenance; this is exploratory '
              'reuse, not fresh holdout confirmation. The candidate pool is small and sparse replay '
              'from zero already differs materially from complete history.', '',
              'See `per_case.csv`, `PAIRED.json`, `AUDIT.json`, `INDEPENDENT_AUDIT.json`, '
              '`MANIFEST.json` and per-case `SELECTIONS.json`/factor files.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method, label in [('refit', 'Refit AGOP'), ('frozen', 'Frozen AGOP')]:
        means = [100*np.mean([r['probability_error'] for r in rows if r['method'] == f'{method}_r{i}']) for i in range(1, 5)]
        axes[0].plot(range(1, 5), means, marker='o', label=label)
    axes[0].axhline(100*summaries['all']['random8'], color='gray', linestyle='--', label='Random8')
    axes[0].axhline(100*summaries['all']['oracle'], color='black', linestyle=':', label='Oracle')
    axes[0].set(xlabel='Round', ylabel='Mean absolute probability error (pp)', xticks=range(1, 5))
    axes[0].legend()
    for key, label in [('probability_error', 'Refit AGOP'), ('random_search_matched', 'Random: selection probes'),
                       ('random_total_matched', 'Random: all replay calls')]:
        means = [100*np.mean([r[key] for r in rows if r['method'] == f'refit_r{i}']) for i in range(1, 5)]
        axes[1].plot(range(1, 5), means, marker='o', label=label)
    axes[1].set(xlabel='Round', ylabel='Mean absolute probability error (pp)', xticks=range(1, 5))
    axes[1].legend()
    fig.suptitle('Pre-encoder → logit AGOP: 18 reused queries, keep 3 of 8')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=180)
    fig.savefig(output / 'comparison.pdf')
    plt.close(fig)
    print(json.dumps(dict(summary=summaries, paired=comparisons['all']), indent=2))


if __name__ == '__main__':
    main()
