"""Audit cached interventions, aggregate without case selection, and render."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import (OUT, PARENT, HORIZONS, EPSILONS, RESPONSE_METHODS, RANKS,
                 read, write, sha, csv_write, verify_lock)

LABELS = {'early': 'Early AGOP (h=1)', 'late_residual': 'Late residual (h=8)',
          'random_complement': 'Random in early complement'}
COLORS = {'early': '#2861a5', 'late_residual': '#cb5728', 'random_complement': '#75816b'}


def main():
    protocol = verify_lock()
    captures = read(OUT / 'CAPTURE.json')['rows']
    nodes = protocol['nodes']
    indices = protocol['partner_indices']
    responses, numerical = [], []
    basis_checks = 0
    for node in nodes:
        bases = np.load(OUT / f'bases_{node}.npz')
        fit = np.load(PARENT / f'fit_{node}.npz')['gradients']
        held = np.load(PARENT / f'test_{node}.npz')['gradients']
        for rank in RANKS:
            early = bases[f'h1_r{rank}'][0]
            for name in bases.files:
                if not name.endswith(f'_r{rank}'):
                    continue
                for u in bases[name]:
                    np.testing.assert_allclose(u.T @ u, np.eye(rank), atol=1e-9)
                    if name.startswith(('late_residual', 'random_complement')):
                        np.testing.assert_allclose(early.T @ u, 0., atol=1e-9)
                    basis_checks += 1
        cache = np.load(OUT / f'response_{node}.npz')
        metadata = read(OUT / f'response_{node}.json')
        assert sha(OUT / f'response_{node}.npz') == metadata['sha256']
        assert metadata['checkpoint_restored'] and metadata['timestamps_unchanged']
        scale = float(cache['scale'])
        for method in RESPONSE_METHODS:
            key = 'h1' if method == 'early' else method
            u = bases[f'{key}_r8'][0]
            slopes = cache[method + '_slopes']
            direct = np.stack([held[:, indices] @ v for v in u.T])
            np.testing.assert_allclose(slopes, direct, rtol=1e-10, atol=1e-12)
            changes = cache[method + '_changes']
            gains = cache[method + '_memory_gains']
            rounding = cache[method + '_input_rounding']
            assert changes.shape == (2, 8, 2, 5, 16)
            assert np.isfinite(changes).all() and np.isfinite(gains).all()
            assert np.isfinite(rounding).all() and np.max(rounding) < .001
            np.testing.assert_allclose(gains[..., 0], gains[..., 1] + gains[..., 2], rtol=1e-10, atol=1e-12)
            assert np.min(gains) >= 0
            derivatives = []
            for ei, relative in enumerate(EPSILONS):
                epsilon = scale * relative
                predicted = epsilon * slopes[:, None] * np.array([1, -1])[None, :, None, None]
                derivatives.append((changes[ei, :, 0] - changes[ei, :, 1]) / (2 * epsilon))
                for hi, h in enumerate(HORIZONS):
                    actual, pred = changes[ei, :, :, hi], predicted[:, :, hi]
                    energy = float(np.mean(actual ** 2))
                    pred_energy = float(np.mean(pred ** 2))
                    independent_energy = float(np.sum((held[hi, indices] @ u) ** 2) / (len(indices) * 8) * epsilon ** 2)
                    assert np.isclose(pred_energy, independent_energy, rtol=1e-12, atol=1e-15)
                    fit_energy = float(np.mean(np.sum((fit[hi] @ u) ** 2, axis=1)) / 8 * epsilon ** 2) if hi < 4 else None
                    responses.append({'node': node, 'method': method, 'relative_step': relative, 'horizon': h,
                        'actual_energy': energy, 'predicted_energy': pred_energy,
                        'fit_agop_energy_same_horizon': fit_energy,
                        'linear_error_energy': float(np.mean((actual - pred) ** 2)),
                        'actual_unit_energy': energy / epsilon ** 2,
                        'predicted_unit_energy': pred_energy / epsilon ** 2,
                        'whole_graph_memory_gain': float(gains[ei, :, :, hi, 0].mean()),
                        'anchor_memory_gain': float(gains[ei, :, :, hi, 1].mean()),
                        'other_memory_gain': float(gains[ei, :, :, hi, 2].mean())})
            def agrees(a, b):
                return np.abs(a - b) <= .002 + .03 * np.maximum(np.abs(a), np.abs(b))
            passed = agrees(derivatives[0], derivatives[1]) & agrees(derivatives[0], slopes) & agrees(derivatives[1], slopes)
            resolved = np.maximum.reduce([np.abs(slopes), np.abs(derivatives[0]), np.abs(derivatives[1])]) >= .002
            numerical.append({'node': node, 'method': method, 'checks': int(passed.size),
                'all_three_agree': int(passed.sum()), 'resolved_checks': int(resolved.sum()),
                'resolved_all_three_agree': int((passed & resolved).sum()),
                'max_relative_input_rounding': float(rounding.max())})
    csv_write(OUT / 'response_table.csv', responses)
    aggregates = []
    for rank in RANKS:
        methods = list(dict.fromkeys(r['method'] for r in captures if r['rank'] == rank))
        for method in methods:
            for h in HORIZONS:
                selected = [r for r in captures if r['rank'] == rank and r['method'] == method and r['horizon'] == h]
                assert len(selected) == len(nodes)
                aggregates.append({'rank': rank, 'method': method, 'horizon': h,
                    'mean_capture': float(np.mean([r['capture'] for r in selected])),
                    'mean_projected_energy': float(np.mean([r['projected_energy'] for r in selected]))})
    calibration = []
    for relative in EPSILONS:
        for method in RESPONSE_METHODS:
            selected = [r for r in responses if r['relative_step'] == relative and r['method'] == method]
            actual = sum(r['actual_energy'] for r in selected)
            predicted = sum(r['predicted_energy'] for r in selected)
            error = sum(r['linear_error_energy'] for r in selected)
            near = [r for r in selected if r['horizon'] != 16]
            calibration.append({'relative_step': relative, 'method': method,
                'energy_weighted_nrmse': float(np.sqrt(error / actual)),
                'actual_over_held_gradient_energy': float(actual / predicted),
                'actual_over_same_horizon_fit_agop_energy_h1_to_h8': float(sum(r['actual_energy'] for r in near) / sum(r['fit_agop_energy_same_horizon'] for r in near)),
                'per_node_nrmse': {str(n): float(np.sqrt(sum(r['linear_error_energy'] for r in selected if r['node'] == n) /
                    sum(r['actual_energy'] for r in selected if r['node'] == n))) for n in nodes}})
    counts = [read(OUT / f'response_{node}.json') for node in nodes]
    result = {'scope': protocol['status'], 'nodes': nodes, 'primary_rank': 8,
        'capture_node_equal_weight': aggregates, 'forward_calibration': calibration,
        'finite_difference_diagnostics': numerical, 'actual_forward_queries': sum(c['forward_queries'] for c in counts),
        'zero_checks': sum(c['zero_checks'] for c in counts), 'response_seconds': sum(c['seconds'] for c in counts),
        'max_rss_mib': max(c['max_rss_mib'] for c in counts)}
    write(OUT / 'RESULTS.json', result)
    write(OUT / 'AUDIT.json', {'passed': True, 'orthonormal_basis_checks': basis_checks,
        'independent_capture_trace_checks': read(OUT / 'CAPTURE.json')['independent_trace_checks'],
        'independent_response_records': len(responses), 'exact_zero_checks': result['zero_checks'],
        'test_gradients_used_for_fitting': False, 'parent_hash_verified': True,
        'numerical_diagnostics_are_reported_not_filtered': True,
        'note': 'Artifact consistency passed; finite-step tolerance failures are retained in RESULTS.json.'})
    render(captures, aggregates, responses)
    write_report(result, captures, responses)
    print({k: result[k] for k in ('actual_forward_queries', 'zero_checks', 'response_seconds', 'max_rss_mib')})


def render(captures, aggregates, responses):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    def value(method, h):
        return next(r['mean_capture'] for r in aggregates if r['rank'] == 8 and r['method'] == method and r['horizon'] == h)
    x = np.arange(5)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout='constrained')
    matrix = np.array([[100 * value(f'h{source}', h) for h in HORIZONS] for source in HORIZONS[:4]])
    im = axes[0].imshow(matrix, vmin=0, vmax=100, cmap='Blues', aspect='auto')
    for i in range(4):
        for j in range(5):
            axes[0].text(j, i, f'{matrix[i,j]:.1f}', ha='center', va='center', color='white' if matrix[i,j]>65 else 'black')
    axes[0].set(xticks=x, xticklabels=HORIZONS, yticks=np.arange(4), yticklabels=HORIZONS[:4],
        xlabel='Evaluation horizon (anchor updates)', ylabel='Fitting horizon (anchor updates)', title='Held-out energy captured by rank-8 AGOP (%)')
    fig.colorbar(im, ax=axes[0], fraction=.04, pad=.03)
    for method, key in [('early', 'h1'), ('late_residual', 'late_residual'), ('random_complement', 'random_complement')]:
        axes[1].plot(x, [100 * value(key, h) for h in HORIZONS], 'o-', color=COLORS[method], label=LABELS[method])
    axes[1].set(xticks=x, xticklabels=HORIZONS, xlabel='Evaluation horizon (anchor updates)',
        ylabel='Held-out gradient energy captured (%)', ylim=(0, 103), title='Early-omitted directions gain relative importance')
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / '01_temporal_transfer.png', dpi=180)
    fig.savefig(OUT / '01_temporal_transfer.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout='constrained')
    for method in RESPONSE_METHODS:
        rows = [r for r in responses if r['method'] == method and r['relative_step'] == .001]
        axes[0].plot(x, [np.mean([r['actual_unit_energy'] for r in rows if r['horizon'] == h]) for h in HORIZONS],
            'o-', label=LABELS[method], color=COLORS[method])
        axes[1].plot(x, [np.mean([r['whole_graph_memory_gain'] for r in rows if r['horizon'] == h]) for h in HORIZONS],
            'o-', label=LABELS[method], color=COLORS[method])
        axes[2].scatter([r['predicted_unit_energy'] for r in rows], [r['actual_unit_energy'] for r in rows],
            s=20, alpha=.7, color=COLORS[method], label=LABELS[method])
    for ax in axes[:2]:
        ax.set(xticks=x, xticklabels=HORIZONS, xlabel='Evaluation horizon (anchor updates)', yscale='log')
    axes[0].set(ylabel='Mean squared logit change / epsilon squared', title='Actual response to 0.1% perturbations')
    axes[1].set(ylabel='Whole-graph memory change squared / epsilon squared', title='Whole-graph state response')
    axes[2].set(xscale='log', yscale='log', xlabel='Gradient-predicted unit response energy',
        ylabel='Actual unit response energy', title='Forward validation: each node and horizon')
    low = min(axes[2].get_xlim()[0], axes[2].get_ylim()[0])
    high = max(axes[2].get_xlim()[1], axes[2].get_ylim()[1])
    axes[2].plot([low, high], [low, high], 'k--', lw=1)
    axes[0].legend(fontsize=8)
    fig.savefig(OUT / '02_forward_validation.png', dpi=180)
    fig.savefig(OUT / '02_forward_validation.pdf')
    plt.close(fig)


def write_report(result, captures, responses):
    agg = result['capture_node_equal_weight']
    def capture(method, h, node=None):
        if node is None:
            return next(r['mean_capture'] for r in agg if r['rank']==8 and r['method']==method and r['horizon']==h)
        return next(r['capture'] for r in captures if r['node']==node and r['rank']==8 and r['method']==method and r['horizon']==h)
    def response(node, h):
        return next(r for r in responses if r['node']==node and r['method']=='late_residual' and r['horizon']==h and r['relative_step']==.001)
    lines = ['# Memory AGOP：早期遗漏的方向会在后期变重要吗？', '',
        '状态：完成。五个节点、一个Wikipedia TGN检查点、一个时间起点。复用已查看过的保留集，因此是探索性后续分析，尚非独立确认。', '',
        f"早期（更新1）AGOP的8维子空间，在同时间保留伙伴上覆盖 **{100*capture('h1',1):.2f}%** 的梯度能量，到更新16仅覆盖 **{100*capture('h1',16):.2f}%**。更新8拟合的8维子空间在更新16覆盖 **{100*capture('h8',16):.2f}%**。", '',
        '百分比是局部预测敏感度能量覆盖，不是准确率。所有方向都在同一个初始172维memory坐标中，评价梯度穿过后续真实事件更新。', '',
        '## 1. 时间迁移矩阵', '',
        '每行只用该时间点64条拟合查询构造AGOP；每列用64个不同伙伴评价。各节点先计算比例，再等权平均。', '',
        '| 拟合时间 | 更新1 | 更新2 | 更新4 | 更新8 | 更新16 |', '|---|---:|---:|---:|---:|---:|']
    for source in HORIZONS[:4]:
        lines.append(f'| 更新{source} | ' + ' | '.join(f'{100*capture(f"h{source}",h):.2f}%' for h in HORIZONS) + ' |')
    lines += ['', '## 2. 早期前8维之外的后期敏感方向', '',
        'Late residual：将更新8的拟合梯度投影到Early正交补，再从剩余AGOP取8维。构造过程没有使用保留梯度。随机对照也在同一个Early正交补中，覆盖率平均32个固定子空间。', '',
        '| 子空间 | 更新1 | 更新2 | 更新4 | 更新8 | 更新16 |', '|---|---:|---:|---:|---:|---:|']
    for method in ['h1', 'late_residual', 'random_complement']:
        lines.append('| ' + {'h1':'Early', 'late_residual':'Late residual', 'random_complement':'Random complement'}[method] + ' | ' + ' | '.join(f'{100*capture(method,h):.2f}%' for h in HORIZONS) + ' |')
    lines += ['', '逐节点同时检查相对覆盖与实际绝对响应。下面的响应倍数来自0.1%真实扰动的均方logit变化除以扰动幅度平方，平均8条正交方向、正负符号和16个保留伙伴。', '',
        '| 节点 | Early更新1覆盖 | Early更新16覆盖 | Residual更新1覆盖 | Residual更新16覆盖 | Residual实际响应8/1 | Residual实际响应16/1 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    growth8 = growth16 = 0
    for node in result['nodes']:
        ratio8 = response(node,8)['actual_unit_energy'] / response(node,1)['actual_unit_energy']
        ratio16 = response(node,16)['actual_unit_energy'] / response(node,1)['actual_unit_energy']
        growth8 += int(ratio8>1)
        growth16 += int(ratio16>1)
        lines.append(f"| {node} | {100*capture('h1',1,node):.2f}% | {100*capture('h1',16,node):.2f}% | {100*capture('late_residual',1,node):.2f}% | {100*capture('late_residual',16,node):.2f}% | {ratio8:.2f}× | {ratio16:.2f}× |")
    lines += ['', f'Late residual的绝对实际响应在更新8高于更新1：{growth8}/5节点；更新16高于更新1：{growth16}/5节点。早期低响应可能接近数值分辨范围，原始幅度与差分一致性均保留，不仅报告倍数。', '',
        '## 3. 真实前向响应与数值范围', '',
        '各子空间都扰动全部8条正交基方向；两个步长、正负配对、独立重放固定事件流。随机补空间前向只取预先固定的第一个子空间，不能把它当成32种子的精确平均。', '',
        'NRMSE和实际/保留梯度能量检验局部线性预测；实际/拟合AGOP能量同时检验拟合伙伴到保留伙伴的能量校准，使用对应时间点的拟合矩阵，仅限更新1–8。前者并非仅靠AGOP就预测了单个logit变化的符号。', '',
        '| 相对扰动 | 方法 | 能量加权NRMSE | 实际/保留梯度能量 | 实际/拟合AGOP能量 |', '|---|---|---:|---:|---:|']
    for row in result['forward_calibration']:
        lines.append(f"| {100*row['relative_step']:.2f}% | {LABELS[row['method']]} | {row['energy_weighted_nrmse']:.4f} | {row['actual_over_held_gradient_energy']:.4f} | {row['actual_over_same_horizon_fit_agop_energy_h1_to_h8']:.4f} |")
    numeric = result['finite_difference_diagnostics']
    checked = sum(r['checks'] for r in numeric)
    passed = sum(r['all_three_agree'] for r in numeric)
    resolved = sum(r['resolved_checks'] for r in numeric)
    resolved_passed = sum(r['resolved_all_three_agree'] for r in numeric)
    lines += ['', f'两个中央差分步长和缓存梯度两两满足原容差（0.002 + 3%相对项）：{passed}/{checked}；其中幅度达到0.002的检查为{resolved}项，通过{resolved_passed}项。未通过项保留在统计中，没有用于筛选节点或方向。', '',
        f"共完成 **{result['actual_forward_queries']:,}** 次扰动查询前向，**{result['zero_checks']}** 次零扰动与原缓存完全一致。前向阶段累计约 **{result['response_seconds']/60:.2f}分钟**，峰值RSS约 **{result['max_rss_mib']/1024:.2f} GiB**。独立trace计算验证1100行覆盖；响应审计验证150行统计、正交性、初始扰动、模型恢复及时间戳一致性。", '',
        '全部梯度继承原实验的FullMaskGradient v2约定：冻结原生float32全掩码attention行的q/k导数，保持原生前向。新增干预使用原生前向，并不依赖修正后的前向值。', '',
        '## 4. 原有对照的完整时间表（8维）', '',
        '这些方法复用更新1/2/4/8共256条拟合查询；与单个时间点64条查询的表不构成等样本预算比较。PCA只使用历史memory，Random不使用梯度。', '',
        '| 方法 | 更新1 | 更新2 | 更新4 | 更新8 | 更新16 |', '|---|---:|---:|---:|---:|---:|']
    for method in ['full','diagonal','mean','pca','random']:
        lines.append(f'| {method} | ' + ' | '.join(f'{100*capture("pooled_"+method,h):.2f}%' for h in HORIZONS) + ' |')
    lines += ['', '## 解释与边界', '',
        '- 这些结果检验的是任务相关敏感子空间随时间的变化。早期主要方向之外可以有后期敏感方向，且可用保留查询和实际小扰动验证。',
        '- Late residual利用了更新8的拟合响应，属于事后识别；没有证明只观察早期查询即可预知后期重要方向。',
        '- 更新16未用于任何子空间构造，但在前一轮已查看过，因此本轮时间转移证据仍属探索性。五个节点共享检查点和轨迹，不当作五次独立训练。',
        '- 全图memory差异和输出响应均有记录；本轮未因果分离遗忘、传播和读取，也没有证明可压缩memory、提高准确率或优于事件解释器。',
        '- 接下来的确认应先锁定新的时间起点和结构选点规则，再检验同样的时间迁移与真实响应指标。', '',
        '## 文件', '',
        '- [时间迁移图](01_temporal_transfer.png) / [PDF](01_temporal_transfer.pdf)',
        '- [实际响应与状态传播图](02_forward_validation.png) / [PDF](02_forward_validation.pdf)',
        '- [1100行完整覆盖结果，含1/4/8/16维](capture_table.csv)',
        '- [150行前向响应结果](response_table.csv)',
        '- [聚合结果与逐节点数值诊断](RESULTS.json)',
        '- [审计](AUDIT.json) · [方案](PLAN.md) · [协议](PROTOCOL.json) · [子空间锁](BASIS_LOCK.json)',
        '- [运行记录](RUN_RECORD.md)', '']
    with (OUT / 'REPORT.md').open('x') as file:
        file.write('\n'.join(lines))


if __name__ == '__main__':
    main()
