import argparse
import csv
import json
from pathlib import Path

import numpy as np

import native_protocol as p
from native_search import choose_probes, space
from run_native_kl import verify
from replay_kl import native_kl


def cluster_comparison(left, right):
    assert [r['case'] for r in left] == [r['case'] for r in right]
    sources = sorted({r['source'] for r in left})
    gains = np.array([b['kl'] - a['kl'] for a, b in zip(left, right)])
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
    helpers, _ = p.source_parts(output)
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
                    observed_error = native_kl(helpers, pref, logits[mask])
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
    output = parser.parse_args().output.resolve()
    complete = p.read(output / 'COMPLETE.json')
    audit(output)
    rows = p.read(output / 'RESULTS.json')
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with (output / 'per_case.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    names = {'memexplainer_native': 'Native MemExplainer (exact solver)',
             'refit_r1': 'One-round AGOP +8', 'refit_final': 'Iterative AGOP (4 rounds)',
             'frozen_final': 'Frozen AGOP (4 rounds)', 'random8': 'Random8, KL-best',
             'random_refit_final_search': 'Random, matched selection probes',
             'random_refit_final_total': 'Random, matched all required replays'}
    values = {name: sorted([r for r in rows if r['method'] == name], key=lambda r: r['case']) for name in names}
    assert all(len(v) == complete['cases'] for v in values.values())
    summary = {name: {metric: float(np.mean([r[metric] for r in records]))
                      for metric in ('kl', 'probability_error')}
               for name, records in values.items()}
    paired = {name: cluster_comparison(values['refit_final'], records)
              for name, records in values.items() if name != 'refit_final'}
    p.save(output / 'SUMMARY.json', summary)
    p.save(output / 'PAIRED.json', paired)
    lines = ['# Native MemExplainer KL evaluation', '',
             'Primary metric: KL(original || selected), in nats; lower is better. '
             'The original MemExplainer probability clipping and normalization are used. '
             'AGOP replay acceptance and random best-of-budget selection now also use this KL. '
             'The previous probability-acceptance run remains preserved in ../native20.', '',
             'Same 20 consecutive targets, full native candidate pools (8–98 events), keep3, '
             'checkpoint, original memory replay and unchanged neighbor lookup. AGOP remains '
             'logit wrt pre-encoder features. Its proposal surrogate remains squared affine-logit residual; '
             'only actual replay acceptance and reporting prioritize native KL.', '',
             '| Method | Mean native KL ↓ | Secondary probability error (pp) |',
             '| --- | ---: | ---: |']
    for name, label in names.items():
        lines.append(f"| {label} | {summary[name]['kl']:.8f} | {100*summary[name]['probability_error']:.4f} |")
    lines += ['', '## Paired KL comparison', '',
              'Gain = comparator KL minus iterative AGOP KL. Positive favors iterative AGOP. '
              '95% intervals resample 10 source-node clusters with 10,000 bootstrap draws. '
              'These intervals condition on the saved random panels.', '',
              '| Comparator | Mean KL gain | Cluster 95% interval | Wins / ties / losses |',
              '| --- | ---: | --- | --- |']
    for name, stats in paired.items():
        lo, hi = stats['cluster_ci95']
        lines.append(f"| {names[name]} | {stats['mean_gain']:+.8f} | [{lo:+.8f}, {hi:+.8f}] | "
                     f"{stats['wins']} / {stats['ties']} / {stats['losses']} |")
    lines += ['', '## Protocol and accounting', '',
              '- Every distinct AGOP round winner and native MemExplainer selection was checked '
              'by executing the original selected-history evaluator body verbatim. Every proposed '
              'candidate is checked independently against saved replay logits during audit.',
              '- MemExplainer native signed attributions and cardinality KL objective are preserved. '
              'MOSEK is unavailable; exact enumeration substitutes for the solver. This is not an '
              'untouched full-script reproduction. The pilot uses 20 targets and keep3.',
              '- Old actual replay features/logits are reused only for matching histories; new histories '
              'and all gradient contexts are physically replayed. Cache parity and finite differences '
              'are checked. Logical replay budgets charge cached required histories. Warm-cache timing '
              'does not establish a speed advantage.',
              '- Random panels are opened after selections are sealed. Random8 reports expected minimum '
              'native KL of eight distinct uniform draws from each panel, not the minimum of the full '
              'panel. At least 512 subsets are sampled, or the whole pool if smaller. Estimates retain '
              'Monte Carlo uncertainty. Total-budget matching includes calibration and search histories; '
              'gradient backward passes remain additional cost.',
              '- The existing native-trained checkpoint has validation AP 0.7867 and test AP 0.7557; '
              'its training became unstable after the early best epoch. These are training-prefix '
              'explanation targets, not held-out model-test cases. No paper-level reproduction or '
              'generalization claim is made.', '',
              '| AGOP method | Mean selection probes | Mean logical replays | Mean gradients |',
              '| --- | ---: | ---: | ---: |']
    for name in ('refit_r1', 'refit_final', 'frozen_final'):
        lines.append('| ' + names[name] + ' | ' + ' | '.join(
            f"{np.mean([r[key] for r in values[name]]):.2f}"
            for key in ('search_replays', 'total_replays', 'gradients')) + ' |')
    checked = p.read(output / 'INDEPENDENT_AUDIT.json')
    logs = p.read(output / 'AUDIT.json')
    physical = sum(a['costs'][m]['physical_native_replays'] for a in logs for m in ('refit', 'frozen'))
    cached = sum(a['costs'][m]['cached_replays'] for a in logs for m in ('refit', 'frozen'))
    lines += ['', f"Completed {checked['rounds']} round audits and {checked['dense_probe_scores']} "
              f"independent dense probe rescoring checks. Physical selector replays: {physical}; "
              f"cached required histories: {cached}. Warm-cache comparison and literal evaluation took "
              f"{complete['seconds']:.1f}s; shared preparation is reused from the original run.", '',
              'Files: SUMMARY.json, PAIRED.json, per_case.csv, AUDIT.json, INDEPENDENT_AUDIT.json, '
              'MANIFEST.json, comparison/*/SELECTIONS.json and original_evaluation_body.py.txt.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh(list(names.values()), [summary[k]['kl'] for k in names],
            color=['#888888', '#97bdd8', '#2371a3', '#d68d42', '#aaaaaa', '#aaaaaa', '#aaaaaa'])
    ax.invert_yaxis()
    ax.set_xlabel('Mean native KL(original || selected), nats; lower is better')
    ax.set_title('Native MemExplainer replay and KL · 20 targets · keep 3')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=180)
    fig.savefig(output / 'comparison.pdf')
    print(json.dumps(dict(summary=summary, paired=paired), indent=2))


if __name__ == '__main__':
    main()
