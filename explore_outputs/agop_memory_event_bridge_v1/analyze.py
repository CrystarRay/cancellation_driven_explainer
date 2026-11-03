"""Report every frozen selector, including negative and near-null cases."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from bridge import HERE, BUDGETS, SEED, read, write, all_removed, choose, scores, sha

LABELS = {'agop_rank8': 'AGOP rank-8 (primary)', 'agop_full': 'Full empirical AGOP',
          'agop_rank1': 'AGOP rank-1', 'memory_diagonal': 'Diagonal memory metric',
          'mean_joint': 'Signed mean-gradient joint', 'single_joint': 'Single-gradient joint',
          'mean_abs_event': 'Mean absolute event response', 'rms_event': 'RMS event response',
          'read_context_only': 'Read-context-only joint', 'recency': 'Recency',
          'singleton_native': 'Native singleton top-k', 'random': 'Uniform random (exact mean)',
          'oracle': 'Exhaustive native oracle (KL)'}


def metrics(original, logits):
    delta = np.asarray(logits, dtype=float) - original
    probability = np.abs(expit(logits) - expit(original))
    kl = np.maximum(0., np.logaddexp(0., logits) - np.logaddexp(0., original) - expit(original) * delta)
    return {'probability_difference': probability, 'kl': kl, 'absolute_logit_change': np.abs(delta)}


def rho(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def table(path, rows):
    with path.open('x', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader(); out.writerows(rows)


def analyze():
    protocol = read(HERE / 'PROTOCOL.json')
    lock = read(HERE / 'SELECTION_LOCK.json')
    assert read(HERE / 'EVALUATION_AUDIT.json')['passed']
    rows, details, diagnostics, fd, geometry = [], [], [], [], []
    removed = all_removed()
    checks = []
    for case, locked in zip(protocol['cases'], lock['files']):
        assert case['id'] == locked['id']
        path = HERE / 'fit' / (case['id'] + '.npz')
        assert sha(path) == locked['npz_sha256']
        assert sha(path.with_suffix('.json')) == locked['json_sha256']
        fitted = np.load(path)
        metadata = read(path.with_suffix('.json'))
        evaluated = np.load(HERE / 'evaluation' / (case['id'] + '.npz'))
        original = float(fitted['original'])
        native = metrics(original, evaluated['logits'])
        # Independent formula checks, in addition to the run-time assertions.
        response = fitted['singleton_memory_delta'] @ fitted['gradients'].T + fitted['singleton_read_context'][:, None]
        expected = np.mean((removed @ response) ** 2, axis=1)
        np.testing.assert_allclose(expected, fitted['score_agop_full'], atol=1e-12, rtol=1e-10)
        np.testing.assert_allclose(np.mean(response, axis=1),
            fitted['singleton_memory_delta'] @ fitted['gradients'].mean(0) + fitted['singleton_read_context'], atol=1e-12)
        details.append({'query': case['id'], 'anchor': case['anchor'], 'partner_kind': case['partner_kind'],
                        'original_probability': float(expit(original)), 'original_logit': original,
                        'empty_panel_probability_difference': float(native['probability_difference'][255]),
                        'empty_panel_logit_change': float(native['absolute_logit_change'][255]),
                        'active_singleton_logit_1e3': int(np.sum(np.abs(fitted['singleton_logits'] - original) > .001)),
                        'active_singleton_memory_1e8': int(np.sum(np.linalg.norm(fitted['singleton_memory_delta'], axis=1) > 1e-8)),
                        'active_singleton_context_1e6': int(np.sum(np.abs(fitted['singleton_read_context']) > 1e-6)),
                        'memory_rank8_fit_energy': metadata['rank8_fit_energy']})
        fd.extend([dict(query=case['id'], **x) for x in metadata['finite_differences']])
        eig = fitted['eigenvalues']
        geometry.append({'query': case['id'], 'rank1_energy': float(eig[0] / eig.sum()) if eig.sum() else None,
                         'rank8_energy': float(eig[:8].sum() / eig.sum()) if eig.sum() else None,
                         'signed_mean_fraction': float(np.sum(fitted['gradients'].mean(0) ** 2) / eig.sum()) if eig.sum() else None})
        for budget in BUDGETS:
            available = np.flatnonzero(removed.sum(1) == 8 - budget)
            for method in LABELS:
                if method == 'random':
                    chosen = None
                    measurement = {key: float(value[available].mean()) for key, value in native.items()}
                elif method == 'oracle':
                    chosen = int(available[np.argmin(native['kl'][available])])
                    measurement = {key: float(value[chosen]) for key, value in native.items()}
                else:
                    chosen = metadata['selections'][method][str(budget)]
                    assert chosen in available
                    assert chosen == choose(fitted[f'score_{method}'], budget, case['events'])
                    measurement = {key: float(value[chosen]) for key, value in native.items()}
                    checks.append((case['id'], method, budget))
                row = {'query': case['id'], 'anchor': case['anchor'], 'partner_kind': case['partner_kind'],
                       'method': method, 'retained': budget, 'removed_mask': chosen,
                       'retained_events': '' if chosen is None else ','.join(str(e) for j, e in enumerate(case['events']) if not chosen & (1 << j)),
                       **measurement}
                rows.append(row)
            # Exclude algorithm context probes and singleton queries from these correlations.
            excluded = set(map(int, fitted['context_masks'])) | {0, *[1 << j for j in range(8)]}
            diagnostic_masks = np.array([m for m in available if m not in excluded], dtype=int)
            logit = native['absolute_logit_change'][diagnostic_masks]
            nonlinear = evaluated['memory_nonadditivity'][diagnostic_masks]
            for method, prediction in [
                    ('additive_rank8', fitted['score_agop_rank8']),
                    ('additive_full', fitted['score_agop_full']),
                    ('additive_single', fitted['score_single_joint']),
                    ('exact_state_rank8', evaluated['exact_rank8']),
                    ('exact_state_full', evaluated['exact_full'])]:
                chosen = choose(prediction, budget, case['events'])
                diagnostics.append({'query': case['id'], 'anchor': case['anchor'], 'retained': budget,
                    'surrogate': method, 'unprobed_subsets': len(diagnostic_masks),
                    'spearman_abs_logit': rho(prediction[diagnostic_masks], logit),
                    'selected_probability_difference': float(native['probability_difference'][chosen]),
                    'selected_kl': float(native['kl'][chosen]),
                    'mean_memory_nonadditivity_norm': float(nonlinear.mean())})
    aggregates = []
    for budget in BUDGETS:
        for method in LABELS:
            selected = [r for r in rows if r['method'] == method and r['retained'] == budget]
            aggregates.append({'method': method, 'retained': budget, 'queries': len(selected),
                **{key: float(np.mean([r[key] for r in selected])) for key in
                   ('probability_difference', 'kl', 'absolute_logit_change')}})
    contrasts = []
    anchors = sorted({c['anchor'] for c in protocol['cases']})
    rng = np.random.default_rng(SEED)
    bootstrap_indices = rng.integers(0, len(anchors), size=(10000, len(anchors)))
    for comparator in LABELS:
        if comparator == 'agop_rank8':
            continue
        for metric in ('probability_difference', 'kl', 'absolute_logit_change'):
            left = {r['query']: r for r in rows if r['method'] == 'agop_rank8' and r['retained'] == 4}
            right = {r['query']: r for r in rows if r['method'] == comparator and r['retained'] == 4}
            differences = np.array([left[c['id']][metric] - right[c['id']][metric] for c in protocol['cases']])
            cluster = np.array([np.mean([left[c['id']][metric] - right[c['id']][metric]
                                for c in protocol['cases'] if c['anchor'] == anchor]) for anchor in anchors])
            ci = np.quantile(cluster[bootstrap_indices].mean(1), [.025, .975])
            contrasts.append({'comparator': comparator, 'metric': metric, 'difference': float(differences.mean()),
                'descriptive_anchor_bootstrap_low': float(ci[0]), 'descriptive_anchor_bootstrap_high': float(ci[1]),
                'wins': int((differences < -1e-12).sum()), 'ties': int((np.abs(differences) <= 1e-12).sum()),
                'losses': int((differences > 1e-12).sum())})
    diagnostic_summary = []
    for budget in BUDGETS:
        for method in sorted({r['surrogate'] for r in diagnostics}):
            selected = [r for r in diagnostics if r['surrogate'] == method and r['retained'] == budget]
            defined = [r['spearman_abs_logit'] for r in selected if r['spearman_abs_logit'] is not None]
            diagnostic_summary.append({'retained': budget, 'surrogate': method, 'defined_queries': len(defined),
                'mean_spearman': float(np.mean(defined)) if defined else None,
                'selected_probability_difference': float(np.mean([r['selected_probability_difference'] for r in selected])),
                'selected_kl': float(np.mean([r['selected_kl'] for r in selected]))})
    result = {'scope': 'conditional 8-event panels; exploratory; one checkpoint and shared query boundary',
        'primary': [r for r in aggregates if r['retained'] == 4], 'all_budgets': aggregates,
        'contrasts': contrasts, 'diagnostics': diagnostic_summary, 'queries': details,
        'geometry': geometry, 'finite_difference_checks': len(fd),
        'finite_difference_pass': sum(r['passed'] for r in fd),
        'finite_difference_resolved': sum(r['resolved'] for r in fd),
        'finite_difference_failures': [r for r in fd if not r['passed']],
        'selector_recomputed_checks': len(checks)}
    primary_masks = {r['query']: r['removed_mask'] for r in rows if r['retained'] == 4 and r['method'] == 'agop_rank8'}
    result['same_primary_selection'] = {method: sum(r['removed_mask'] == primary_masks[r['query']]
        for r in rows if r['retained'] == 4 and r['method'] == method)
        for method in LABELS if method not in ('random', 'oracle')}
    write(HERE / 'RESULTS.json', result)
    table(HERE / 'full_table.csv', rows)
    table(HERE / 'aggregate_table.csv', aggregates)
    table(HERE / 'paired_contrasts.csv', contrasts)
    table(HERE / 'subset_diagnostics.csv', diagnostics)
    table(HERE / 'query_details.csv', details)
    write(HERE / 'FINITE_DIFFERENCES.json', fd)
    write(HERE / 'ANALYSIS_AUDIT.json', {'passed': True, 'selection_recomputations': len(checks),
          'subset_predictions_per_query': 256, 'queries': len(details), 'response_formula_checks': len(details)})
    report(result)
    print(json.dumps({'primary': result['primary'], 'diagnostics': result['diagnostics'],
                     'fd_pass': result['finite_difference_pass'], 'fd_total': len(fd)}), flush=True)


def report(result):
    fit = read(HERE / 'SELECTION_LOCK.json')
    evaluation = read(HERE / 'EVALUATION_AUDIT.json')
    primary = {r['method']: r for r in result['primary']}
    lines = ['# AGOP memory geometry → event retention: conditional pilot', '',
        '状态：实验完成。Wikipedia/TGN，20个查询、5个anchor，共享一个历史起点和查询边界。', '',
        '**这是条件解释：每个查询只在8个候选事件中做选择，候选之外的历史固定。不能把本表当作整段历史解释，或直接对比MemExplainer论文成绩。**', '',
        '## 主结果：保留4/8个事件', '',
        '概率差和KL都是原预测与保留事件后预测的差异，越低越好。绝对logit变化是辅助尺度。', '',
        '| 方法 | 概率差 ↓ | KL ↓ | 绝对logit变化 ↓ |', '|---|---:|---:|---:|']
    for method, label in LABELS.items():
        row = primary[method]
        lines.append(f"| {label} | {row['probability_difference']:.6f} | {row['kl']:.6f} | {row['absolute_logit_change']:.6f} |")
    lines += ['', '## 所有保留预算：平均概率差', '',
              '| 方法 | 保留2/8 | 保留4/8 | 保留6/8 |', '|---|---:|---:|---:|']
    for method, label in LABELS.items():
        values = [next(x['probability_difference'] for x in result['all_budgets']
                       if x['method'] == method and x['retained'] == k) for k in BUDGETS]
        lines.append('| ' + label + ' | ' + ' | '.join(f'{v:.6f}' for v in values) + ' |')
    lines += ['', '## 几何是否改变选择', '',
              '以下为主预算下，与rank-8方法选择完全相同的查询数量（总计20）。', '',
              '| 方法 | 相同选择数 |', '|---|---:|']
    for method in ('agop_full', 'agop_rank1', 'mean_joint', 'single_joint', 'mean_abs_event', 'recency'):
        lines.append(f"| {LABELS[method]} | {result['same_primary_selection'][method]} |")
    rank1 = [x['rank1_energy'] for x in result['geometry'] if x['rank1_energy'] is not None]
    lines += ['', f'上下文拟合AGOP的第一方向平均占能量{100 * np.mean(rank1):.2f}%。这只描述本次单目标、16个历史上下文的拟合梯度；不等同于旧实验的多伙伴保留集95.14%。']
    lines += ['', '## 算法与协议', '',
        '- 复用起点row 134000的已审计memory，重放接下来2000个事件。所有查询在row 136000之前的严格时间边界；没有使用之后的事件或旧实验的未来梯度。',
        '- 候选选择只依据历史结构。优先4个邻居采样中出现的事件和4个影响读取节点memory的其他事件，不足时按最近事件补足；20个查询全部保留。',
        '- 删除事件同时作用于memory更新和邻居历史，允许更老邻居回填；原生200事件批次边界不变。其余历史固定，起点前memory保持既有值。',
        '- 每个候选的memory差来自单事件真实重放。额外计算固定完整memory时，该事件引起的读取情境变化（含邻居和last_update）。',
        '- 在16个事先固定的历史子集上下文中，对同一个目标logit求query-time memory梯度。AGOP用Gram矩阵求特征方向，主方法保留8维；若数值有效秩不足8则保留全部有效方向。',
        '- 本次坐标是窗口中896个节点在查询边界的memory（共154112维），不是旧实验单个节点的172维初始memory。经验矩阵最多16秩，不能把它的谱集中度当作新的低维发现；这里测试的是事件保留效果。候选事件数8和子空间维数8是两个独立预算。',
        '- 联合选择最小化“各删除事件贡献相加后的平均平方预测变化”。只做穷举小面板优化，不读取最终组合效果；全部选择先锁定，之后再评估256种真实历史。',
        '- Full保留全部经验AGOP方向；Diagonal对memory坐标和读取标量构成的增广度量取对角；Mean/Single使用同样事件映射；事件排名控制按平均绝对/均方根响应选择。',
        '- Native singleton top-k额外使用8个实际单事件删除预测；随机为同预算全部子集的精确平均。Native oracle按真实KL挑最优，只作为KL诊断下界，其概率差不保证也是最小，不能当高效方法。', '',
        '## 成对比较（主方法减对照，负值更好）', '',
        '区间按5个anchor成组bootstrap，仅描述这些相关案例；不是跨模型总体置信结论。', '',
        '| 对照 | 概率差差值 | 描述性95%区间 | 胜/平/负 |', '|---|---:|---|---|']
    for row in result['contrasts']:
        if row['metric'] == 'probability_difference':
            lines.append(f"| {LABELS[row['comparator']]} | {row['difference']:+.6f} | [{row['descriptive_anchor_bootstrap_low']:+.6f}, {row['descriptive_anchor_bootstrap_high']:+.6f}] | {row['wins']}/{row['ties']}/{row['losses']} |")
    lines += ['', '## 区分加法映射误差与几何度量误差', '',
        '以下相关性只在未用于算法梯度上下文探测的同预算子集上计算，目标是实际绝对logit变化。Exact-state诊断使用组合的实际memory差和固定memory读取变化，成本很高，不是替换主算法的结果。', '',
        '| 代理分数 | 主预算相关性均值 | 有定义查询数 | 所选集合概率差 |', '|---|---:|---:|---:|']
    for row in result['diagnostics']:
        if row['retained'] == 4:
            corr = 'undefined' if row['mean_spearman'] is None else f"{row['mean_spearman']:.4f}"
            lines.append(f"| {row['surrogate']} | {corr} | {row['defined_queries']} | {row['selected_probability_difference']:.6f} |")
    lines += ['', '## 数值验证与成本', '',
        f"- 主查询方向差分：{result['finite_difference_pass']}/{result['finite_difference_checks']}项通过，两步长为每节点memory尺度的0.1%/0.03%；所有失败项保留在FINITE_DIFFERENCES.json。",
        '- 使用之前披露的FullMaskGradient v2：仅修正完全掩码attention行的q/k导数，所有预测值和重放使用原生前向。',
        '- 独立原生重放核对主选择、保留全部、删除全部；快速邻居过滤与完整重建的native finder在smoke上完全一致。',
        f"- 选择与构造阶段共{fit['seconds'] / 60:.2f}分钟；穷举评价阶段{evaluation['seconds'] / 60:.2f}分钟。成本含上下文重放，不把缓存计算计为免费。",
        f"- 选择阶段调用：`{json.dumps(fit['counts'], sort_keys=True)}`。",
        f"- 穷举/审计阶段调用：`{json.dumps(evaluation['counts'], sort_keys=True)}`。",
        f"- 峰值RSS {max(fit['max_rss_mib'], evaluation['max_rss_mib']):.1f} MiB。", '',
        '## 范围', '',
        '该pilot是解释算法开发，不是独立测试集上的最终benchmark。没有训练模型，没有执行MemExplainer/TempME/TGNNExplainer，没有证明跨起点/跨模型泛化。8维memory敏感度覆盖率不能替代本次事件保留评价。', '',
        '完整数据：full_table.csv（所有方法、查询、预算），aggregate_table.csv，paired_contrasts.csv，subset_diagnostics.csv，query_details.csv。原始梯度和事件变化在fit/，全部256种原生预测在evaluation/。']
    (HERE / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    analyze()
