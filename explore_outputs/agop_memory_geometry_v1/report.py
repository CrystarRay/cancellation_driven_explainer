"""Render all frozen comparisons without choosing a favorable rank or case."""
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import HERE, HORIZONS, read, write
from geometry import METHODS, RANKS

LABELS = {'full': 'Full AGOP', 'diagonal': 'Diagonal AGOP', 'mean': 'Mean + random',
          'pca': 'Memory PCA', 'random': 'Random'}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / (name + '.png'), dpi=180)
    fig.savefig(HERE / (name + '.pdf'))
    plt.close(fig)


def main():
    geometry = read(HERE / 'GEOMETRY.json')
    cases, rows = geometry['cases'], geometry['capture_table']
    nodes = [c['node'] for c in cases]
    responses = [r for node in nodes for r in read(HERE / f'response_{node}.json')['records']]
    render_only = '--figures-only' in sys.argv
    if not render_only:
        with (HERE / 'response_table.csv').open('x', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(responses[0]))
            writer.writeheader()
            writer.writerows(responses)

    def value(node, method, rank=8, horizon='pooled_1_2_4_8'):
        matches = [r['capture'] for r in rows if r['node'] == node and r['method'] == method
                   and r['rank'] == rank and r['horizon'] == horizon]
        assert len(matches) == 1
        return matches[0]

    aggregate = [{'method': method, 'rank': rank, 'horizon': horizon,
                  'mean_capture': float(np.mean([value(n, method, rank, horizon) for n in nodes]))}
                 for rank in RANKS for horizon in ['pooled_1_2_4_8'] + list(map(str, HORIZONS)) for method in METHODS]
    differences = []
    for method in METHODS[1:]:
        diffs = np.array([value(n, 'full') - value(n, method) for n in nodes])
        rng = np.random.default_rng(20261031)
        bootstrap = diffs[rng.integers(0, len(nodes), (10000, len(nodes)))].mean(1)
        differences.append({'control': method, 'paired_differences': diffs.tolist(),
            'mean_difference': float(diffs.mean()), 'positive_cases': int((diffs > 0).sum()),
            'descriptive_case_bootstrap_95': np.quantile(bootstrap, [.025, .975]).tolist()})
    calibration = []
    for relative in (.001, .01):
        for method in METHODS:
            selected = [r for r in responses if r['relative_epsilon'] == relative and r['method'] == method]
            actual = sum(r['actual_mean_square'] for r in selected)
            pred = sum(r['predicted_mean_square'] for r in selected)
            error = sum(r['linear_error_mean_square'] for r in selected)
            near = [r for r in selected if r['horizon'] != 16]
            calibration.append({'relative_epsilon': relative, 'method': method,
                'response_energy_weighted_linear_nrmse': float(np.sqrt(error / actual)),
                'actual_over_held_gradient_energy': float(actual / pred),
                'actual_over_fit_agop_energy_h1_to_8': float(sum(r['actual_mean_square'] for r in near) /
                    sum(r['fit_agop_predicted_mean_square'] for r in near)),
                'per_node_linear_nrmse': {str(n): float(np.sqrt(sum(r['linear_error_mean_square'] for r in selected if r['node'] == n) /
                    sum(r['actual_mean_square'] for r in selected if r['node'] == n))) for n in nodes}})
    summary = {'primary_rank': 8, 'node_equal_weight_capture': aggregate,
        'primary_paired_comparisons': differences, 'response_calibration': calibration,
        'case_count': 5, 'query_gradient_count': 2880, 'response_forward_count': 16000,
        'response_zero_checks': 400,
        'scope': 'one checkpoint, one temporal origin, five structurally selected nodes; candidate link logits'}
    if render_only:
        assert read(HERE / 'RESULTS.json') == summary
    else:
        write(HERE / 'RESULTS.json', summary)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for c in cases:
        e = np.array(c['fit_eigenvalues'])
        axes[0].plot(np.arange(1, 33), np.cumsum(e / e.sum())[:32], label=str(c['node']))
        axes[1].plot([r['queries'] for r in c['sample_curve']], [r['heldout_capture_r8'] for r in c['sample_curve']], 'o-', label=str(c['node']))
    axes[0].set(xlabel='Subspace dimension', ylabel='Cumulative fitting gradient energy', ylim=(0, 1.02), title='Spectrum at shared initial memory')
    axes[1].set(xlabel='Fitting queries (four horizons)', ylabel='Held-out capture, rank 8', ylim=(0, 1.02), title='Fixed held-out partners; nested sample sets')
    axes[0].axvline(8, color='black', ls=':', alpha=.3)
    axes[1].set_xscale('log', base=2)
    axes[1].set_xticks([32, 64, 128, 256], ['32', '64', '128', '256'])
    axes[1].legend(title='Anchor node')
    save(fig, '01_spectrum_convergence')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, horizon, title in zip(axes, ['pooled_1_2_4_8', '16'], ['Held-out partners, updates 1/2/4/8', 'Temporal transfer, update 16']):
        matrix = np.array([[value(n, m, horizon=horizon) for m in METHODS] for n in nodes])
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap='viridis', aspect='auto')
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f'{matrix[i,j]:.3f}', ha='center', va='center', color='black' if matrix[i,j] > .65 else 'white')
        ax.set_xticks(range(5), [LABELS[m] for m in METHODS], rotation=30, ha='right')
        ax.set_yticks(range(5), list(map(str, nodes)))
        ax.set(title=title, ylabel='Anchor node')
    # Reserve a separate axis so layout adjustment cannot move the heatmap
    # underneath an already positioned colorbar.
    fig.subplots_adjust(left=.07, bottom=.27, right=.88, top=.88, wspace=.3)
    color_axis = fig.add_axes([.91, .27, .018, .61])
    fig.colorbar(im, cax=color_axis, label='Gradient energy captured')
    fig.savefig(HERE / '02_heldout_capture.png', dpi=180)
    fig.savefig(HERE / '02_heldout_capture.pdf')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for c in cases:
        label = str(c['node'])
        axes[0].plot(HORIZONS, c['horizon_traces'], 'o-', label=label)
        drift = [0.] + [r['projector_distance'] for r in c['temporal_geometry'] if r['from'] == 1]
        drift_line, = axes[1].plot(HORIZONS[:4], drift, 'o-', label=label)
        axes[1].plot(HORIZONS[:4], np.array(c['horizon_bootstrap_distance_quantiles'])[:, 1], ':',
                     color=drift_line.get_color(), alpha=.55)
        rs = [r for r in responses if r['node'] == c['node'] and r['method'] == 'full' and r['relative_epsilon'] == .001]
        all_gain = [np.mean([r['whole_graph_memory_gain'] for r in rs if r['horizon'] == h]) for h in HORIZONS]
        anchor_gain = [np.mean([r['anchor_memory_gain'] for r in rs if r['horizon'] == h]) for h in HORIZONS]
        line, = axes[2].plot(HORIZONS, all_gain, 'o-', label=label)
        axes[2].plot(HORIZONS, anchor_gain, '--', color=line.get_color(), alpha=.8)
    axes[0].set(yscale='log', ylabel='Mean squared held-out gradient norm', title='Absolute future sensitivity')
    axes[1].set(ylabel='Normalized projector distance', ylim=(0, 1.02), title='Drift from update 1 (solid)\nBootstrap median variation (dotted)')
    axes[2].set(yscale='log', ylabel='Memory difference energy / input energy', title='Whole graph (solid), anchor (dashed)\nTwo Full-AGOP directions, 0.1% input')
    for ax in axes:
        ax.set_xscale('log', base=2)
        ax.set_xticks(HORIZONS, list(map(str, HORIZONS)))
        ax.set_xlabel('Anchor memory-update count')
    axes[0].legend(title='Anchor node', fontsize=8)
    save(fig, '03_temporal_geometry')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for ax, relative in zip(axes, (.001, .01)):
        extent = 0.
        for mi, method in enumerate(METHODS):
            actual, predicted = [], []
            for node in nodes:
                cache = np.load(HERE / f'response_{node}.npz')
                for di in range(2):
                    tag = f'{method}_d{di}_e{relative}'
                    actual.extend(cache[tag + '_actual'].ravel())
                    predicted.extend(cache[tag + '_predicted'].ravel())
            ax.scatter(predicted, actual, s=5, alpha=.3, color=colors[mi], label=LABELS[method], rasterized=True)
            extent = max(extent, max(map(abs, actual)), max(map(abs, predicted)))
        ax.plot([-extent, extent], [-extent, extent], 'k--', lw=1)
        ax.set(xlabel='Held-out gradient prediction of logit change', ylabel='Actual native-forward logit change',
               title=f'Initial-memory perturbation: {relative:.1%}', xlim=(-extent, extent), ylim=(-extent, extent))
    axes[1].legend(markerscale=3, fontsize=8)
    save(fig, '04_response_calibration')
    print('Rendered four PNG/PDF figures; existing metrics verified unchanged.' if render_only else
          'Wrote aggregate metrics, response table, and four PNG/PDF figures.')


if __name__ == '__main__':
    main()
