"""Render the locked diagnostic; never changes proposals or evaluation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from full_matrix import HERE, PATHS, LABELS, FRACTIONS, read, write, digest

NAMES = {'wikipedia_tgat': 'Wikipedia / TGAT', 'reddit_tgat': 'Reddit / TGAT',
         'wikipedia_tgn': 'Wikipedia / TGN*', 'reddit_tgn': 'Reddit / TGN*'}
MAIN = ['full_agop', 'agop_diagonal', 'mean_abs_gradient', 'gradient_joint', 'gradient', 'recent']


def interval(values):
    return '[' + ', '.join(f'{v:+.3e}' if 0 < abs(v) < .0001 else f'{v:+.4f}' for v in values) + ']'


def main():
    results = read(HERE / 'RESULTS.json')
    settings = results['settings']
    # Independently check that every inherited method retains exactly its old
    # query/budget metric, despite the new full-matrix selection pathway.
    inherited_checks = 0
    optimizer = {}
    for key, source in PATHS.items():
        old = read(source / 'evaluation.json')['cases']
        selections = read(HERE / key / 'selections.json')['cases']
        local_winners = 0
        total_winners = 0
        objective_gains = []
        for q, (case, selected) in enumerate(zip(old, selections, strict=True)):
            for metric in case['metrics']:
                for curve in metric['curves']:
                    value = settings[key]['methods'][metric['method']]['per_query'][str(curve['fraction'])][q]
                    np.testing.assert_allclose(value, curve['mean_absolute_change'], atol=1e-12, rtol=0)
                    inherited_checks += 1
            for budget in selected['budgets']:
                for rep in budget['methods']['full_agop']:
                    total_winners += 1
                    local_winners += rep['starts'][rep['winning_start']]['locally_optimal']
                    objective_gains.append(rep['objective'] - rep['diagonal_start_full_objective'])
        assert min(objective_gains) >= -1e-8
        optimizer[key] = {'selected_sets': total_winners, 'locally_optimal_winners': local_winners,
                          'minimum_predicted_gain_over_diagonal': min(objective_gains)}

    lines = [
        '# Full empirical AGOP for joint event selection', '',
        'The full n-by-n empirical AGOP is now used directly in a set objective, '
        '`1_S.T @ G @ 1_S`, retaining all off-diagonal entries. '
        'Each estimate still uses 16 cached gradients and therefore has rank at most 16. '
        'This is a four-setting diagnostic on the existing 20 queries per setting, '
        'not a fresh validation cohort.', '',
        '**Result:** at the primary 25% budget, full AGOP has a lower mean deletion '
        'effect than diagonal AGOP in all four settings. Only the Reddit/TGAT '
        'diagonal contrast excludes zero in its confidence interval; the other '
        'three are unresolved. Full AGOP loses to recency in every setting, with '
        'all four family-adjusted intervals below zero. The tested full-matrix '
        'selector therefore does not support the proposed improvement.', '',
        'Full AGOP has a slightly higher mean than single-gradient joint selection '
        'in all four settings, but none of those nominal 95% intervals excludes '
        'zero. The pooled set-score diagnostic also ranks native removal effects '
        'less well with full AGOP than with diagonal scoring in all four settings '
        'at 25%. This is evidence of a limitation in this surrogate-to-removal '
        'mapping, not proof of its cause or rejection of every full-AGOP approach.', '',
        '**Metric:** mean absolute native logit change after deleting the stated '
        'fraction of candidate events. Higher means a larger prediction perturbation. '
        'These numbers are not the previous approximately 0.83 Spearman scores, '
        'accuracy, or probability percentage points.', '',
        '**TGN\*:** cached gradients use the previously disclosed fully masked-row '
        'derivative correction. Native forwards remain unchanged and released '
        'earlier memory is fixed. New evaluation and independent replay use the '
        'unmodified model, with no correction active.', '',
        '## Primary result: delete 25%', '',
        '| Method | ' + ' | '.join(NAMES.values()) + ' |',
        '|---|' + '---:|' * 4,
    ]
    for name in LABELS:
        lines.append('| ' + LABELS[name] + ' | ' + ' | '.join(
            f"{settings[key]['methods'][name]['mean_absolute_change']['0.25']:.4f}" for key in PATHS) + ' |')
    lines += ['', '## Paired primary contrasts', '',
        'Full AGOP minus each comparator at 25%. Paired query bootstrap, 10000 '
        'resamples, seed20261027. Family intervals use 99.375% per contrast for '
        'the eight planned comparisons. Context seeds are averaged within query. '
        'The intervals do not remove the exploratory nature of these reused cohorts.', '',
        '| Setting | Comparator | Difference | 95% interval | Family interval | Wins/ties/losses |',
        '|---|---|---:|---|---|---|']
    for key, row in settings.items():
        for comparator in ('agop_diagonal', 'recent'):
            c = row['full_minus_at_25pct'][comparator]
            lines.append(f"| {NAMES[key]} | {LABELS[comparator]} | {c['mean']:+.4f} | "
                         f"{interval(c['ci95'])} | {interval(c['ci_family8'])} | "
                         f"{c['wins']}/{c['ties']}/{c['losses']} |")
    lines += ['', '## Single-gradient joint control', '',
        'Both joint selectors use the same four deterministic starts and at most '
        '20 best-improvement swaps per start. For the single-gradient objective '
        '`(sum g_i)^2`, the positive/negative signed-gradient starts contain the '
        'exact optimum, checked analytically. Full AGOP has no global-optimality '
        'guarantee. The control costs one backward versus 16 per AGOP estimate; '
        'both are taken from cache in this run.', '',
        '| Setting | Full minus single-gradient joint | Nominal 95% interval | Wins/ties/losses |',
        '|---|---:|---|---|']
    for key, row in settings.items():
        c = row['full_minus_at_25pct']['gradient_joint']
        lines.append(f"| {NAMES[key]} | {c['mean']:+.4f} | {interval(c['ci95'])} | "
                     f"{c['wins']}/{c['ties']}/{c['losses']} |")
    lines += ['', '## All budgets and all eleven selectors', '',
              'Each budget is solved independently; selected sets need not be nested. '
              'Original candidate support and ascending-event-ID ties are retained. '
              'Older events outside that support do not refill sampler slots.', '']
    for key, row in settings.items():
        lines += [f'### {NAMES[key]}', '', '| Method | Delete 10% | Delete 25% | Delete 50% |',
                  '|---|---:|---:|---:|']
        for name, label in LABELS.items():
            values = row['methods'][name]['mean_absolute_change']
            lines.append('| ' + label + ' | ' + ' | '.join(f'{values[str(f)]:.4f}' for f in FRACTIONS) + ' |')
        lines.append('')
    lines += ['## Set-score diagnostic', '',
        'At each query and budget, score the same unique union of the eleven '
        'selectors\' proposals (including all random32 sets) and correlate each '
        'prediction with actual absolute native removal. Full AGOP predicts '
        'sqrt(mean_k(sum_i g_ki)^2); the diagonal control predicts '
        'sqrt(sum_i mean_k g_ki^2). The mean-absolute control predicts '
        'sum_i mean_k |g_ki|, and the single-gradient control predicts |sum_i g_i|. '
        'Average within-query Spearman across context seeds, then queries.', '',
        'This pool is conditioned on the methods being compared. Easy random '
        'proposals may inflate correlations. A strong pool correlation does not '
        'imply the best extreme selected set, cross-cohort generalization, or '
        'nonlinear interactions. No undefined query is silently omitted.', '',
        '| Setting | Budget | Full AGOP | Diagonal | Mean absolute | Single-gradient joint |',
        '|---|---:|---:|---:|---:|---:|']
    for key, row in settings.items():
        for f in FRACTIONS:
            diagnostics = row['signal_diagnostic'][str(f)]
            values = []
            for name in ('full_agop', 'agop_diagonal', 'mean_abs_gradient', 'gradient_joint'):
                value = diagnostics[name]['mean_spearman']
                values.append('undefined' if value is None else f'{value:.4f}')
            lines.append(f'| {NAMES[key]} | {f:.0%} | ' + ' | '.join(values) + ' |')
    lines += ['', '## Optimizer and verification', '',
        'Top-diagonal is one of the four starts, and every retained swap improves '
        'the full objective. Thus the selected full objective is at least the '
        'diagonal-start full objective, checked using the independent '
        'mean-squared-gradient-sum formula. This guarantee applies to the '
        'surrogate objective, not the observed structural removal effect.', '',
        '| Setting | Final sets locally optimal | Nonlocal starts at cap | 25% overlap with diagonal | New native calls | Independently replayed histories | Maximum logit error |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for key, row in settings.items():
        opt = optimizer[key]
        lines.append(f"| {NAMES[key]} | {opt['locally_optimal_winners']}/{opt['selected_sets']} | "
                     f"{row['optimizer']['nonlocal_at_cap']}/{row['optimizer']['starts']} | "
                     f"{row['full_vs_diagonal_overlap']['0.25']:.1%} | {row['new_native_calls']} | "
                     f"{row['audit']['replay_calls']} | {row['audit']['max_logit_error']:.1g} |")
    lines += ['',
        'Local optimality means no single improving swap above the fixed numeric '
        'threshold; it does not certify a global optimum. The cap was not increased '
        'after observing results.', '',
        f"Four controlled tests passed. All {sum(r['audit']['selection_checks'] for r in settings.values())} "
        f"selection records passed regeneration/cardinality/arithmetic checks. All {inherited_checks} "
        'inherited query-by-method-by-budget means exactly match the earlier table '
        'within 1e-12. Independently loaded native models replayed all unique '
        'selected histories, including reused controls, with memory/finder restoration checked. '
        f"There were {sum(r['new_native_calls'] for r in settings.values())} new native forwards "
        f"and {sum(r['audit']['replay_calls'] for r in settings.values())} replay forwards, "
        'zero new backward passes, and no training.', '',
        '## Interpretation boundaries', '',
        'Full-matrix information can help a joint response surrogate without '
        'guaranteeing larger native deletion effects. Off-diagonal AGOP entries '
        'measure gradient alignment; even a linear additive predictor may have '
        'dense AGOP. The gradients describe small continuous changes to message '
        'amplitudes around 1, while removing events changes sampling and attention '
        'structure. The empirical matrix uses 16 contexts, one checkpoint per '
        'setting and already studied queries. Neither a positive nor negative '
        'result establishes the behavior of every full-AGOP estimator or selector.', '',
        'The retained nine controls are the local diagnostic controls previously '
        'audited. IG64 retains its documented quadrature/discontinuity limitations. '
        'This is not a complete official-explainer or SOTA benchmark.', '',
        'Machine-readable details: RESULTS.json, full_table.csv, each setting\'s '
        'selections/evaluation/audit/signal_diagnostic files. Protocol, source '
        'hashes, commands and comparison boundaries are in PROTOCOL.md, plan.json, '
        'README.md and COMPARABILITY_REPORT.md.', '',
    ]
    with (HERE / 'REPORT.md').open('x') as file:
        file.write('\n'.join(lines))
    write(HERE / 'FINAL_CHECKS.json', {'passed': True, 'inherited_metric_checks': inherited_checks,
          'optimizer': optimizer, 'results_sha256': digest(HERE / 'RESULTS.json')})

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    plot_methods = ['full_agop', 'agop_diagonal', 'mean_abs_gradient', 'gradient_joint', 'recent']
    colors = ['#2563eb', '#d97706', '#059669', '#7c3aed', '#dc2626']
    styles = ['-', '--', ':', '-.', '-']
    for ax, (key, row) in zip(axes.flat, settings.items(), strict=True):
        for name, color, style in zip(plot_methods, colors, styles, strict=True):
            values = row['methods'][name]['mean_absolute_change']
            ax.plot([10, 25, 50], [values[str(f)] for f in FRACTIONS], marker='o',
                    color=color, linestyle=style, label=LABELS[name], linewidth=2)
        ax.set_title(NAMES[key])
        ax.set_xticks([10, 25, 50])
        ax.set_xlabel('Candidate events removed (%)')
        ax.set_ylabel('Mean absolute logit change')
        ax.grid(alpha=.2)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, .04))
    fig.suptitle('Full AGOP joint event selection: existing 20 queries per setting', y=.985)
    fig.text(.5, .015, 'TGN*: corrected cached gradients; unchanged native forwards and fixed earlier memory. '
             'Exploratory means; no new cohort.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .11, 1, .96))
    fig.savefig(HERE / 'results.png', dpi=180)
    fig.savefig(HERE / 'results.pdf')
    plt.close(fig)
    print(json.dumps({'report': str(HERE / 'REPORT.md'), 'inherited_checks': inherited_checks,
                      'optimizer': optimizer}, indent=2))


if __name__ == '__main__':
    main()
