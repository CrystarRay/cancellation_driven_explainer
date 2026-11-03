"""Readable Chinese report from audited caches; formulas intentionally plain text."""
import numpy as np
from core import HERE, HORIZONS, read
from geometry import METHODS, RANKS
from report import LABELS


def main():
    g, result = read(HERE / 'GEOMETRY.json'), read(HERE / 'RESULTS.json')
    q, audit = read(HERE / 'QUALIFICATION.json'), read(HERE / 'FINAL_AUDIT.json')
    assert audit['passed']
    cases, table = g['cases'], g['capture_table']
    nodes = [c['node'] for c in cases]
    def aggregate(method, rank=8, horizon='pooled_1_2_4_8'):
        return next(r['mean_capture'] for r in result['node_equal_weight_capture']
                    if r['method'] == method and r['rank'] == rank and r['horizon'] == horizon)
    def item(node, method, rank=8, horizon='pooled_1_2_4_8'):
        return next(r['capture'] for r in table if r['node'] == node and r['method'] == method and r['rank'] == rank and r['horizon'] == horizon)
    lines = ['# TGN memory AGOP 几何：五节点机制实验', '',
        '状态：执行完成，最终审计通过。日期：2026-10-31（本地时间）。原始 PLAN.md 保留为计划记录。', '',
        f"主结果：Full AGOP 的8维子空间平均覆盖 **{aggregate('full'):.2%}** 的保留查询梯度能量；"
        f"Diagonal AGOP 为 **{aggregate('diagonal'):.2%}**，平均梯度加随机补空间为 **{aggregate('mean'):.2%}**。", '',
        '**这里的百分比是局部预测敏感度的能量覆盖，不是分类准确率。** 输入空间为一个节点起点处的172维memory，所有未来查询的梯度都穿过真实事件更新回到同一个起点。', '',
        '## 设置与主结果', '',
        '固定 Wikipedia TGN、一个时间起点、5个按事件结构选出的节点。每个节点使用64个拟合伙伴和64个不重合的保留伙伴，每组各半历史邻居与历史未连接候选。'
        '在第1/2/4/8次memory更新后拟合或评价，额外保留第16次更新作为时间转移。'
        '总计1280个拟合梯度、1600个保留梯度；这些相关查询不视为2880次独立实验。', '',
        '以下按节点先算比例，再对5个节点等权平均。所有方法都是8维；随机及平均梯度补空间对照平均32个固定种子。', '',
        'Mean + random 使用带正负号的mean(g)作为一个方向，再补足7个随机正交方向；它不是此前事件gate实验中的mean(abs(g))打分。', '',
        '| 方法 | 保留伙伴，更新1/2/4/8 | 更新16时间转移 |', '|---|---:|---:|']
    for m in METHODS:
        lines.append(f"| {LABELS[m]} | {aggregate(m):.2%} | {aggregate(m,horizon='16'):.2%} |")
    lines += ['', '逐节点的主结果：', '', '| 节点 | Full AGOP | Diagonal | Mean + random | PCA | Random |', '|---|---:|---:|---:|---:|---:|']
    for n in nodes:
        lines.append(f'| {n} | ' + ' | '.join(f'{item(n,m):.2%}' for m in METHODS) + ' |')
    lines += ['', '配对差值是 Full AGOP 减对应对照，单位为百分点。区间仅描述对这5个节点重复抽样的波动，不能当作跨模型总体推断。', '',
        '| 对照 | 平均差值 | Full较高节点数 | 节点bootstrap描述性95%区间 |', '|---|---:|---:|---:|']
    for r in result['primary_paired_comparisons']:
        lo, hi = r['descriptive_case_bootstrap_95']
        lines.append(f"| {LABELS[r['control']]} | {100*r['mean_difference']:+.2f} | {r['positive_cases']}/5 | [{100*lo:.2f}, {100*hi:.2f}] |")
    lines += ['', '## 维数与时间距离', '', '所有预先指定维数都列出；主结果仍是8维。', '',
        '| 维数 | Full AGOP | Diagonal | Mean + random | PCA | Random |', '|---|---:|---:|---:|---:|---:|']
    for rank in RANKS:
        lines.append(f'| {rank} | ' + ' | '.join(f'{aggregate(m,rank):.2%}' for m in METHODS) + ' |')
    lines += ['', '逐更新距离的8维覆盖：', '', '| 更新次数 | Full AGOP | Diagonal | Mean + random | PCA | Random |', '|---|---:|---:|---:|---:|---:|']
    for h in HORIZONS:
        lines.append(f'| {h} | ' + ' | '.join(f"{aggregate(m,horizon=str(h)):.2%}" for m in METHODS) + ' |')
    lines += ['', '## 几何是否超过单一平均方向', '',
        '平均梯度外积与梯度协方差之和等于AGOP。但协方差非零可能只是同方向上的幅值或符号变化，因此另列“平均方向以外的能量”。', '',
        '| 节点 | 拟合首方向能量 | 拟合前8方向能量 | 有效秩 | 均值外积/总trace | 平均方向外能量 |', '|---|---:|---:|---:|---:|---:|']
    for c in cases:
        lines.append(f"| {c['node']} | {c['top1_fraction']:.2%} | {c['top8_fraction']:.2%} | {c['effective_rank']:.2f} | {c['mean_outer_trace_fraction']:.2%} | {c['energy_outside_mean_direction']:.2%} |")
    lines += ['', '有效秩使用归一化特征值的熵指数，不是硬性非零特征值个数。256条拟合查询多于172个坐标，但查询间相关性仍然存在。', '',
        '子空间距离0表示相同、1表示正交；比较投影矩阵，避免特征向量符号造成假变化。Bootstrap按伙伴成组抽样，保留同一伙伴在各时间距离上的关联。', '',
        '| 节点 | 两半拟合距离 | Bootstrap距离中位数 [2.5%,97.5%] | 更新1→8距离 | 32条拟合的保留覆盖 | 256条拟合的保留覆盖 |', '|---|---:|---:|---:|---:|---:|']
    for c in cases:
        lo, med, hi = c['bootstrap_projector_distance_quantiles']
        drift = next(r['projector_distance'] for r in c['temporal_geometry'] if r['from']==1 and r['to']==8)
        lines.append(f"| {c['node']} | {c['split_half']['projector_distance']:.3f} | {med:.3f} [{lo:.3f},{hi:.3f}] | {drift:.3f} | {c['sample_curve'][0]['heldout_capture_r8']:.2%} | {c['sample_curve'][-1]['heldout_capture_r8']:.2%} |")
    lines += ['', '高能量覆盖和精确子空间方向稳定性是两件事：本次两半距离约0.30–0.49，不能将整个8维子空间称为完全稳定。'
        '更新1→8的距离约0.78–0.87，均高于对应单个时间点bootstrap距离的97.5%分位数；这支持描述性的时间方向变化，但不是正式的联合显著性检验。'
        '这里变化的是“哪些起始memory方向影响未来查询”，不等于直接观察到memory向量本身作刚性旋转。', '',
        '绝对敏感度使用保留查询平均梯度平方范数；下面同时报告尺度，避免只看归一化覆盖。', '',
        '| 节点 | 更新1能量 | 更新16能量 | 更新16/更新1 |', '|---|---:|---:|---:|']
    for c in cases:
        a,b = c['horizon_traces'][0],c['horizon_traces'][-1]
        lines.append(f"| {c['node']} | {a:.5g} | {b:.5g} | {b/a:.5g} |")
    unresolved = {(r['node'],r['horizon']) for r in table if not r['resolved']}
    lines += ['', f'低于预先锁定梯度能量分辨阈值的节点/距离组合：{len(unresolved)}。原始能量均保留。', '',
        '## 独立真实前向干预', '',
        '每种方法取2个固定单位方向，在起始memory施加正负配对的0.1%和1%相对L2扰动，独立重放相同事件流。'
        '每个距离评价预定的16个保留伙伴，共16000次扰动查询前向，以及400次零扰动一致性检查。'
        '这部分的随机对照只有2个子空间样本，不能与主表32种子的覆盖估计混为同等精度。', '',
        'NRMSE = sqrt(平均预测误差平方 / 平均真实变化平方)，越低越好。实际/预测能量接近1表示平方响应校准较好。'
        '“保留梯度预测”检验局部线性近似；“拟合AGOP预测”还包含拟合分布向新伙伴转移的误差。', '',
        '| 扰动幅度 | 方法 | 响应能量加权NRMSE | 实际/保留梯度预测能量 | 实际/拟合AGOP预测能量，更新1–8 |', '|---|---|---:|---:|---:|']
    for r in result['response_calibration']:
        lines.append(f"| {r['relative_epsilon']:.1%} | {LABELS[r['method']]} | {r['response_energy_weighted_linear_nrmse']:.4f} | {r['actual_over_held_gradient_energy']:.4f} | {r['actual_over_fit_agop_energy_h1_to_8']:.4f} |")
    lines += ['', 'Full AGOP的逐节点响应校准，避免聚合值掩盖差异：', '',
        '| 节点 | 0.1%扰动NRMSE | 1%扰动NRMSE | 0.1%扰动实际/拟合AGOP能量，更新1–8 |', '|---|---:|---:|---:|']
    for n in nodes:
        small = next(r for r in result['response_calibration'] if r['method']=='full' and r['relative_epsilon']==.001)
        large = next(r for r in result['response_calibration'] if r['method']=='full' and r['relative_epsilon']==.01)
        rs = [r for r in read(HERE / f'response_{n}.json')['records'] if r['method']=='full' and r['relative_epsilon']==.001 and r['horizon']!=16]
        ratio = sum(r['actual_mean_square'] for r in rs) / sum(r['fit_agop_predicted_mean_square'] for r in rs)
        lines.append(f"| {n} | {small['per_node_linear_nrmse'][str(n)]:.4f} | {large['per_node_linear_nrmse'][str(n)]:.4f} | {ratio:.4f} |")
    lines += ['', '全图memory差异与anchor自身差异分别记录在response_table.csv；其他节点的差异不能被当作anchor信息已经消失。该观察不单独分离“保留”“传播”和“读取”机制。', '',
        '## 数值资格与审计', '',
        f"- 主案例100项方向差分检查全部满足冻结容差，其中{sum(r['resolved'] for r in q['directions'])}项高于分辨阈值，其余低幅值项仅满足绝对容差。原生autograd仅{sum(r['vanilla_passed'] for r in q['directions'])}/100项通过。",
        '- 差分使用相对步长0.001和0.0003，要求两者相互一致并与修正梯度一致；容差为0.002 + 3% × 两者绝对值的最大值。不能将抽查通过解释为所有方向都严格可微。',
        '- 全部几何使用FullMaskGradient v2：冻结原生float32全掩码attention行中的q/k导数，保留原生前向值及value路径导数。这是明确限定的数值导数约定，不能称为未经修正的TGN autograd。',
        f"- 原生批次对照：6个前缀批次、69个smoke未来批次、85个主实验未来批次，以及{len(audit['perturbed_native_batches'])}个有限扰动批次；memory最大差异均为0，时间戳完全相同。",
        '- 2880个主查询的修正前后预测值完全相同。3项解析递归/Gramian/旋转信号测试通过。',
        f"- 最终审计验证{audit['source_hash_checks']}个源文件/协议哈希、{audit['asset_hash_checks']}个资产哈希、{audit['orthonormal_basis_checks']}个正交基，独立重算{audit['independent_capture_checks']}项覆盖指标，并核对{audit['response_record_checks']}项方向、前向响应及预测记录。",
        '- 首次拟合的JSON写盘失败已保留；修复仅转换NumPy布尔值。重跑第一个节点的所有缓存数组与失败尝试完全相同。', '',
        '## 解释边界', '',
        '这是一个检查点、一个起点、5个满足活跃度及历史度数要求的节点。结果只涉及固定候选查询分布附近的局部memory敏感度。'
        '没有证明全图低维、全局可观测性、长期稳定记忆、事件因果重要性或可无损压缩memory；也没有测量准确率提升。', '',
        '与此前事件gate AGOP相比，这次改变了输入坐标、平均对象和评价目标，因此不能把这里的覆盖率与事件删除相关系数直接比较。'
        '更进一步的确认应先使用新的时间起点和节点结构条件，再考虑选择性保留/压缩实验。', '',
        '## 图与完整数据', '',
        '- [谱与样本数收敛](01_spectrum_convergence.png) · [PDF](01_spectrum_convergence.pdf)',
        '- [保留查询覆盖](02_heldout_capture.png) · [PDF](02_heldout_capture.pdf)',
        '- [时间几何、绝对敏感度与传播](03_temporal_geometry.png) · [PDF](03_temporal_geometry.pdf)',
        '- [预测与真实干预响应](04_response_calibration.png) · [PDF](04_response_calibration.pdf)',
        '- [全部600行覆盖结果](capture_table.csv) · [500行前向响应结果](response_table.csv)',
        '- [聚合结果](RESULTS.json) · [几何诊断](GEOMETRY.json) · [最终审计](FINAL_AUDIT.json)',
        '- [运行记录](RUN_RECORD.md) · [科学变更](SCIENTIFIC_CHANGELOG.md) · [可比性边界](COMPARABILITY_REPORT.md)',
        '- [原计划](PLAN.md) · [冻结数值协议](NUMERICAL_PROTOCOL.json) · [案例选择](selection.json) · [拟合锁](FIT_LOCK.json)', '',
        '所有梯度、子空间、方向与配对前向变化保存在本目录NPZ缓存。MANIFEST.json记录最终文件哈希。', '']
    fit_audits = [r['audit'] for r in read(HERE / 'FIT_LOCK.json')['cases']]
    other_audits = [read(HERE / f'{stage}_{n}_audit.json') for n in nodes for stage in ('test',)]
    response_audits = [read(HERE / f'response_{n}.json') for n in nodes]
    all_audits = fit_audits + other_audits + response_audits
    seconds = sum(a['seconds'] for a in all_audits)
    peak = max(a['max_rss_mib'] for a in all_audits) / 1024
    lines += [f'主拟合、保留梯度及前向响应阶段累计墙钟时间约{seconds/60:.1f}分钟，峰值进程RSS约{peak:.2f} GiB；不包含工程验证、失败尝试及报告分析时间。预算上限为CPU4小时、16 GiB。', '']
    with (HERE / 'REPORT.md').open('x') as file:
        file.write('\n'.join(lines))
    print('Wrote REPORT.md')


if __name__ == '__main__':
    main()
