import argparse
import csv
import json
from pathlib import Path

import numpy as np

import native_protocol as p
from native_search import choose_probes, space
from run_native import verify


def cluster_comparison(left, right):
    assert [r['case'] for r in left] == [r['case'] for r in right]
    sources = sorted({r['source'] for r in left})
    gains = np.array([b['probability_error'] - a['probability_error'] for a, b in zip(left, right)])
    grouped = [gains[[r['source'] == source for r in left]] for source in sources]
    rng = np.random.default_rng(2026110804)
    means = []
    for _ in range(10000):
        selected = rng.integers(0, len(grouped), size=len(grouped))
        means.append(float(np.concatenate([grouped[i] for i in selected]).mean()))
    return dict(mean_gain=float(gains.mean()), cluster_ci95=np.quantile(means, [.025, .975]).tolist(),
                wins=int(np.sum(gains > 1e-10)), ties=int(np.sum(abs(gains) <= 1e-10)),
                losses=int(np.sum(gains < -1e-10)), source_clusters=len(sources))


def audit(output):
    verify(output)
    cases = p.read(output / 'CASES.json')
    logs = {a['case']: a for a in p.read(output / 'AUDIT.json')}
    count, checked_scores = 0, 0
    for case in cases:
        if case['id'] not in logs:
            continue
        root = output / 'comparison' / case['id']
        assert p.sha(root / 'SELECTIONS.json') == logs[case['id']]['selections_sha256']
        selection = p.read(root / 'SELECTIONS.json')
        native = p.read(output / 'native' / f"{case['id']}.json")
        assert case['events'] == sorted(map(int, native['contributions']))
        assert len(selection['memexplainer']['events']) == case['keep']
        indices, masks = space(len(case['events']), case['keep'])
        zref = native['logit']
        pref = float(np.exp(-np.logaddexp(0., -zref)))
        n = len(case['events'])
        for name in ('refit', 'frozen'):
            with np.load(root / name / 'replayed_features.npz') as data:
                features = {int(m): x for m, x in zip(data['masks'], data['X'])}
                logits = {int(m): z for m, z in zip(data['masks'], data['logits'])}
            visited = set()
            best_error = float('inf')
            first_g = None
            for r in selection[name]:
                with np.load(Path(r['factors'])) as fit:
                    x, y, g = fit['X'], fit['Y'], fit['G']
                assert p.sha(Path(r['factors'])) == r['factors_sha256']
                assert g.shape == x.shape == (min(4, n) + 1, 1720)
                np.testing.assert_allclose(x, [features[m] for m in r['fit_contexts']], atol=1e-12)
                np.testing.assert_allclose(y, [logits[m] for m in r['fit_contexts']], atol=1e-9)
                with np.load(root / name / f"scores_{r['round']}.npz") as data:
                    scores = data['scores']
                proposal_indices = choose_probes(scores, indices, masks, visited)
                assert [masks[i] for i in proposal_indices] == r['probes']
                # Independent dense feature prediction for the actual probes.
                center = r['center']
                origin = features[center]
                toggle_changes = [features[center ^ (1 << i)] - origin for i in range(n)]
                for index in proposal_indices:
                    mask = masks[index]
                    predicted = origin.copy()
                    for i in range(n):
                        if ((mask ^ center) >> i) & 1:
                            predicted += toggle_changes[i]
                    residuals = y + np.sum(g * (predicted - x), axis=1) - zref
                    assert abs(float(np.mean(residuals ** 2)) - scores[index]) < 1e-7
                    observed_error = abs(float(np.exp(-np.logaddexp(0., -logits[mask]))) - pref)
                    assert abs(observed_error - r['errors'][str(mask)]) < 1e-10
                    best_error = min(best_error, observed_error)
                    checked_scores += 1
                assert abs(best_error - r['best_error']) < 1e-10
                assert r['best_mask'].bit_count() == case['keep']
                visited.update(r['probes'])
                if first_g is None:
                    first_g = g.copy()
                elif name == 'frozen':
                    np.testing.assert_array_equal(g, first_g)
                count += 1
    artifacts = [output / 'CASES.json', output / 'RESULTS.json', output / 'AUDIT.json',
                 output / 'original_evaluation_body.py.txt']
    artifacts += sorted((output / 'native').glob('*.json'))
    artifacts += sorted((output / 'comparison').glob('*/random_panel.npz'))
    p.save(output / 'INDEPENDENT_AUDIT.json', dict(passed=True, rounds=count, dense_probe_scores=checked_scores,
                                                  source=str(Path(__file__).resolve()), source_sha256=p.sha(Path(__file__)),
                                                  artifacts={str(path): p.sha(path) for path in artifacts}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    complete = p.read(output / 'COMPLETE.json')
    audit(output)
    rows = p.read(output / 'RESULTS.json')
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with (output / 'per_case.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    names = {'memexplainer_native': 'Native MemExplainer (exact solver)',
             'refit_r1': 'One-round AGOP +8', 'refit_final': 'Iterative AGOP (up to 4 rounds)',
             'frozen_final': 'Frozen AGOP (up to 4 rounds)', 'random8': 'Random8',
             'random_refit_final_search': 'Random, matched selection probes',
             'random_refit_final_total': 'Random, matched all replay calls'}
    values = {name: sorted([r for r in rows if r['method'] == name], key=lambda r: r['case']) for name in names}
    assert all(len(v) == complete['cases'] for v in values.values())
    summary = {name: dict(probability_error=float(np.mean([r['probability_error'] for r in records])),
                          kl=float(np.mean([r['kl'] for r in records]))) for name, records in values.items()}
    paired = {name: cluster_comparison(values['refit_final'], records)
              for name, records in values.items() if name != 'refit_final'}
    p.save(output / 'SUMMARY.json', summary)
    p.save(output / 'PAIRED.json', paired)
    cases = p.read(output / 'CASES.json')[:complete['cases']]
    counts = [len(c['events']) for c in cases]
    attribution_audits = [p.read(output / 'native' / f"{c['id']}.json")['audit'] for c in cases]
    native_comparison = paired['memexplainer_native']
    lines = ['# Iterative AGOP under native MemExplainer evaluation', '',
             f"Completed {complete['cases']} consecutive native targets, keeping three events (capped only if fewer exist).",
             f"Candidate counts: min / mean / max = {min(counts)} / {np.mean(counts):.2f} / {max(counts)}. No top-eight prefilter.", '',
             f"Iterative AGOP's mean probability-error gain over native MemExplainer is "
             f"{100*paired['memexplainer_native']['mean_gain']:+.4f} percentage points; "
             f"its gain over frozen-AGOP iteration is {100*paired['frozen_final']['mean_gain']:+.4f} points. "
             'Positive gains favor iterative AGOP. Additional search and refitting are distinct comparisons.', '',
             'Lower error and KL are better. Probability errors are percentage points; KL is in nats.', '',
             '| Method | Mean probability error (pp) | Mean KL(original || selected) |',
             '| --- | ---: | ---: |']
    for name, label in names.items():
        lines.append(f"| {label} | {100*summary[name]['probability_error']:.4f} | {summary[name]['kl']:.6f} |")
    lines += ['', '## Paired comparison', '',
              'Gain = comparator error minus iterative-AGOP error. Positive favors iterative AGOP. '
              'Bootstrap resamples source-node clusters, preserving repeated targets from the same source. '
              'The shared training prefix/checkpoint still limits generalization.', '',
              '| Comparator | Mean gain (pp) | Source-cluster 95% interval | Wins / ties / losses |',
              '| --- | ---: | --- | --- |']
    for name, stats in paired.items():
        lines.append(f"| {names[name]} | {100*stats['mean_gain']:+.4f} | "
                     f"[{100*stats['cluster_ci95'][0]:+.4f}, {100*stats['cluster_ci95'][1]:+.4f}] | "
                     f"{stats['wins']} / {stats['ties']} / {stats['losses']} |")
    lines += ['', '## What is native, and what is adapted', '',
              '- Original Wikipedia explanation data loader, train-data neighbor finder, 100 warm-up '
              'batches of 100 events, tracing from batch zero, depth-5 attribution, and no child pruning.',
              '- Original native topology/memory/decoder attribution body; original padding-event removal. '
              'Both methods receive the entire native attribution support. AGOP sees event IDs, not LRP scores.',
              '- Original selected-history evaluation body is executed verbatim for the MemExplainer '
              'selection and every distinct AGOP round winner. It resets memory, replays selected events '
              'within the original batches, and keeps the original neighbor finder. Target-batch events '
              'are not moved into historical replay.',
              '- The original integer optimization requires MOSEK, unavailable here. Exhaustive enumeration '
              'solves the identical cardinality-constrained signed-logit KL objective globally. Objective '
              'agreement is checked against the original expression. This is an optimizer substitution, '
              'not an untouched end-to-end script run.',
              '- The bounded pilot uses 20 targets instead of the configuration’s 500 and supported '
              'given-number budget 3 instead of sweeping 1–5. Unchanged-message attribution is memoized '
              'using the previously qualified adapter and checked against full native execution.',
              '- The existing checkpoint was trained by the native script (validation AP 0.7867, test AP '
              '0.7557), but its training run became unstable after the early best epoch. No retraining '
              'or paper-level model-performance reproduction is claimed.', '',
              '## Compute and random controls', '',
              '| Method | Mean selection probes | Mean total native replays | Mean gradients | Mean seconds |',
              '| --- | ---: | ---: | ---: | ---: |']
    for name in ('refit_r1', 'refit_final', 'frozen_final'):
        records = values[name]
        lines.append('| ' + names[name] + ' | ' + ' | '.join(
            f"{np.mean([r[key] for r in records]):.2f}"
            for key in ('search_replays', 'total_replays', 'gradients', 'seconds')) + ' |')
    prep = p.read(output / 'PREPARE.json')
    lines += ['', f"Shared native preparation: {prep['seconds']:.1f}s. Comparison including random controls and "
              f"literal native audits: {complete['seconds']:.1f}s. Peak comparison RSS: {complete['peak_rss_kib']/1024:.1f} MiB.", '',
              'Per-method times include derivative checks and factor serialization. Native attribution '
              'preparation supplies the common pool and is reported separately. Total replay budgets '
              'charge calibration and search; backward passes remain extra. No matched-runtime claim.', '',
              'Random8 is the expected best of eight distinct subsets from a uniform sampled panel. '
              'Panels contain at least 512 subsets (or the entire smaller pool) and are enlarged if '
              'needed for the matched-budget control. Averaging over panel sampling gives the full-pool '
              'random-search expectation; finite panels retain Monte Carlo uncertainty. Their outcomes '
              'are opened only after method selections are sealed. No panel minimum is called an oracle.', '',
              'The cluster-bootstrap intervals condition on the saved random panels; they do not '
              'separately propagate Monte Carlo panel uncertainty.', '',
              '## Scope and audit', '',
              f"There are {native_comparison['source_clusters']} distinct source-node clusters in this prefix. "
              'These consecutive native targets are training-prefix explanation cases, not held-out '
              'model-test examples. They were not selected by favorable explanation outcomes. They '
              'must not be pooled with or directly ranked against the earlier 18 restricted-pool cases.', '',
              'Native replay/capture parity, full-pool exact optimizer checks, feature-gradient '
              'finite differences, full-versus-memoized warm-up, dense-feature rescoring, source hashes '
              'and frozen-gradient invariance passed. The standalone literal evaluator, source/case '
              'locks, native attributions, factor files and random panels are preserved.', '',
              f"Maximum native attribution versus decoder logit discrepancy: "
              f"{max(abs(a['decoder_forward_error']) for a in attribution_audits):.3e}. "
              f"Maximum contribution-conservation residual including padding: "
              f"{max(abs(a['including_padding_conservation_error']) for a in attribution_audits):.3e}. "
              'The native method removes padding-event relevance before selecting; this rule is preserved.', '',
              'Files: `per_case.csv`, `PAIRED.json`, `AUDIT.json`, `INDEPENDENT_AUDIT.json`, '
              '`MANIFEST.json`, `native/*.json`, `comparison/*/SELECTIONS.json`, and '
              '`original_evaluation_body.py.txt`.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = list(names)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh([names[k] for k in keys], [100*summary[k]['probability_error'] for k in keys],
            color=['#888888', '#97bdd8', '#2371a3', '#d68d42', '#aaaaaa', '#aaaaaa', '#aaaaaa'])
    ax.invert_yaxis()
    ax.set_xlabel('Mean absolute probability error (percentage points; lower is better)')
    ax.set_title('Native MemExplainer protocol · 20 consecutive targets · full pools · keep 3')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=180)
    fig.savefig(output / 'comparison.pdf')
    print(json.dumps(dict(summary=summary, native_paired=native_comparison), indent=2))


if __name__ == '__main__':
    main()
