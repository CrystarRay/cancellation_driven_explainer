"""Standalone scientific figure; all methods remain in the CSV/report."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from bridge import HERE, read

result = read(HERE / 'RESULTS.json')
with (HERE / 'full_table.csv').open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), constrained_layout=True)
methods = [('agop_rank8', 'AGOP rank-8', '#176baf'), ('mean_joint', 'Mean-gradient joint', '#d16c24'),
           ('mean_abs_event', 'Mean absolute response', '#9467bd'), ('recency', 'Recency', '#2f8b58'),
           ('random', 'Random (exact mean)', '#777777')]
for method, label, color in methods:
    data = [x for x in result['all_budgets'] if x['method'] == method]
    axes[0].plot([x['retained'] for x in data], [100 * x['probability_difference'] for x in data],
                 marker='o', color=color, label=label, linewidth=1.8)
axes[0].set(xlabel='Events retained out of 8 candidates', ylabel='Probability difference (percentage points)',
            title='Conditional fidelity — lower is better', xticks=[2, 4, 6])
axes[0].legend(fontsize=8, frameon=False)
anchors = sorted({r['anchor'] for r in rows})
for anchor in anchors:
    a = {r['query']: float(r['probability_difference']) for r in rows
         if r['anchor'] == anchor and r['method'] == 'agop_rank8' and r['retained'] == '4'}
    b = {r['query']: float(r['probability_difference']) for r in rows
         if r['anchor'] == anchor and r['method'] == 'mean_joint' and r['retained'] == '4'}
    axes[1].scatter([100 * b[q] for q in a], [100 * a[q] for q in a], label=anchor, s=38, alpha=.85)
limit = max(axes[1].get_xlim()[1], axes[1].get_ylim()[1])
axes[1].plot([0, limit], [0, limit], '--', color='#777777', linewidth=1)
axes[1].set(xlim=(-.01 * limit, limit), ylim=(-.01 * limit, limit),
            xlabel='Mean-gradient joint probability difference (pp)', ylabel='AGOP rank-8 probability difference (pp)',
            title='Retain 4/8: AGOP vs shared-probe mean gradient')
axes[1].legend(title='Anchor', fontsize=8, title_fontsize=8, frameon=False)
for ax in axes:
    ax.grid(alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('Wikipedia / TGN · 20 queries · Other history fixed\nTwo queries fail local derivative checks and remain included', fontsize=11)
fig.savefig(HERE / 'results.png', dpi=180)
fig.savefig(HERE / 'results.pdf')
