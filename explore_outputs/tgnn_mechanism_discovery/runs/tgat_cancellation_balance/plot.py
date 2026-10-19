"""Standalone figures for the prespecified held-out condition evaluation."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[2]
analysis = json.loads((BASE / 'results/tgat_cancellation_balance_analysis.json').read_text())
fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
colors = ['#3478a6', '#d17b39']
for i, (dataset, row) in enumerate(analysis['datasets'].items()):
    color = colors[i]
    a = row['auc']['score']
    lo, hi = a['cluster_bootstrap_95_interval']
    axes[0].errorbar(i, a['auc'], yerr=[[a['auc'] - lo], [hi - a['auc']]],
                     fmt='o', color=color, capsize=5)
    axes[0].text(i, hi + .014, f"{a['auc']:.3f}", ha='center', fontsize=10)
    for j, group in enumerate(('low', 'high')):
        g = row['groups'][group]
        lo, hi = g['bootstrap_95_interval']
        x = j + (i - .5) * .24
        axes[1].errorbar(x, g['mean'], yerr=[[g['mean'] - lo], [hi - g['mean']]],
                         fmt='o', capsize=5, color=color, label=dataset.title() if j == 0 else None)
    b = row['brier_improvement']
    lo, hi = b['bootstrap_95_interval']
    axes[2].errorbar(i, b['mean'], yerr=[[b['mean'] - lo], [hi - b['mean']]],
                     fmt='o', color=color, capsize=5)
axes[0].axhline(.5, color='grey', linestyle=':', label='Chance')
axes[0].axhline(.65, color='grey', linestyle='--', label='Prespecified minimum')
axes[0].set(title='Positive balance-score AUROC', ylabel='Pooled-event AUROC', ylim=(.4, .85))
axes[0].legend(fontsize=8, loc='upper right')
axes[1].set(title='Frozen groups: balance < .5 / ≥ .5', ylabel='Query-weighted cancellation rate')
axes[1].set_xticks([0, 1], ['Low balance', 'High balance'])
axes[1].legend(fontsize=8)
axes[2].axhline(0, color='grey', linestyle=':')
axes[2].set(title='Adding balance to frozen controls', ylabel='Brier improvement (positive is better)')
for a in (axes[0], axes[2]):
    a.set_xticks(np.arange(2), [d.title() for d in analysis['datasets']])
    a.set_xlim(-.35, 1.35)
for a in axes:
    a.spines[['top', 'right']].set_visible(False)
    a.grid(axis='y', alpha=.15)
fig.suptitle('TGAT historical cancellation: prospective endpoint-reuse balance test\n'
             '100 unseen query contexts per dataset; 95% query-bootstrap intervals', fontsize=11)
for suffix in ('png', 'pdf'):
    fig.savefig(BASE / f'TGAT_CANCELLATION_BALANCE.{suffix}', dpi=220)
