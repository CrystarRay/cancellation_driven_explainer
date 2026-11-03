"""Independent permutation audit and transparent reporting of all five windows."""
from itertools import permutations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import (OUT, GEOMETRY, TEMPORAL, CORNERS, FACTORS, EPSILONS,
                 FIT_INDICES, TEST_INDICES, read, write, sha, csv_write, shapley, verify)

LABELS = ['Anchor perturbation change', 'Other-node perturbation change', 'Readout context']
COLORS = ['#2870ad', '#d38b32', '#348167']


def permutation_contributions(values):
    allocations = []
    for order in permutations(range(3)):
        state, assigned = [0, 0, 0], np.zeros(3)
        for factor in order:
            old = values[CORNERS.index(tuple(state))]
            state[factor] = 1
            assigned[factor] = values[CORNERS.index(tuple(state))] - old
        allocations.append(assigned)
    return np.mean(allocations, axis=0)


def main():
    protocol = verify()
    previous_indices = read(GEOMETRY / 'NUMERICAL_PROTOCOL.json')['response_partner_indices']
    assert not set(TEST_INDICES) & set(previous_indices)
    for case in read(GEOMETRY / 'selection.json')['cases']:
        assert not set(case['fit_partners']) & set(case['test_partners'])
    lock = read(OUT / 'WINDOW_LOCK.json')
    assert sha(OUT / 'PROTOCOL.json') == lock['protocol_sha256']
    corner_rows, rows, dense_rows, audits = [], [], [], []
    inactive_anchor_checks = 0
    for window, config in zip(lock['windows'], protocol['cases']):
        node = window['node']
        assert sha(OUT / f'fit_{node}.npz') == window['fit_cache_sha256']
        fitted = np.load(OUT / f'fit_{node}.npz')
        fit_energy = np.mean(fitted['changes'] ** 2, axis=(0,1,3)) / (.001 * float(fitted['scale'])) ** 2
        np.testing.assert_array_equal(fit_energy, fitted['unit_energy'])
        assert int(np.argmax(np.diff(fit_energy))) == window['before_index']
        for boundary, energy in zip(config['boundaries'], fit_energy):
            dense_rows.append({'node': node, **boundary, 'fit_unit_response_energy': float(energy)})
        audit = read(OUT / f'patch_{node}.json')
        assert sha(OUT / f'patch_{node}.npz') == audit['sha256']
        assert audit['fixed_checkpoint_restored'] and audit['timestamps_unchanged']
        audits.append(audit)
        data = np.load(OUT / f'patch_{node}.npz')
        assert data['changes'].shape == (2,8,2,8,16)
        assert np.isfinite(data['changes']).all()
        if window['anchor_incident_events'] == 0:
            # Without an anchor update, changing the anchor-delta factor is a null intervention.
            for ci in range(4):
                np.testing.assert_array_equal(data['changes'][:,:,:,ci], data['changes'][:,:,:,ci+4])
                inactive_anchor_checks += 1
        assert np.isfinite(data['state_gains']).all() and np.min(data['state_gains']) >= 0
        np.testing.assert_allclose(data['state_gains'][...,0], data['state_gains'][...,1] + data['state_gains'][...,2], atol=1e-12)
        for ei, relative in enumerate(EPSILONS):
            epsilon = relative * float(data['scale'])
            energy = np.mean(data['changes'][ei] ** 2, axis=(0,1,3)) / epsilon ** 2
            contributions = shapley(energy)
            np.testing.assert_allclose(contributions, permutation_contributions(energy), rtol=1e-12, atol=1e-14)
            change = float(energy[-1] - energy[0])
            assert abs(contributions.sum() - change) < 1e-10 * max(1., abs(change))
            state_gains = data['state_gains'][ei].mean(axis=(0,1))
            for ci, bits in enumerate(CORNERS):
                corner_rows.append({'node': node, 'relative_step': relative,
                    'anchor_after': bits[0], 'other_nodes_after': bits[1], 'readout_after': bits[2],
                    'unit_response_energy': float(energy[ci])})
            rows.append({'node': node, 'relative_step': relative,
                'before_stop': window['before']['stop'], 'after_stop': window['after']['stop'],
                'anchor_updates_before': window['before']['anchor_updates'],
                'anchor_updates_after': window['after']['anchor_updates'],
                'event_count': window['event_count'], 'anchor_incident_events': window['anchor_incident_events'],
                'before_energy': float(energy[0]), 'after_energy': float(energy[-1]), 'energy_increase': change,
                'after_over_before': float(energy[-1] / energy[0]) if energy[0] > 0 else None,
                **{factor: float(value) for factor, value in zip(FACTORS, contributions)},
                'largest_positive_factor': FACTORS[int(np.argmax(contributions))] if max(contributions) > 0 else None,
                'increase_resolved': bool(change >= .002**2),
                'before_resolved': bool(energy[0] >= .002**2), 'after_resolved': bool(energy[-1] >= .002**2),
                'whole_memory_gain_before': float(state_gains[0,0]), 'whole_memory_gain_after': float(state_gains[1,0]),
                'anchor_memory_gain_before': float(state_gains[0,1]), 'anchor_memory_gain_after': float(state_gains[1,1]),
                'other_memory_gain_before': float(state_gains[0,2]), 'other_memory_gain_after': float(state_gains[1,2])})
    stability = []
    for window in lock['windows']:
        node_rows = [r for r in rows if r['node']==window['node']]
        first, second = node_rows
        a,b = (np.array([r[f] for f in FACTORS]) for r in (first,second))
        stability.append({'node':window['node'], 'contribution_relative_l2_difference':float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30)),
            'largest_factor_same': first['largest_positive_factor']==second['largest_positive_factor'],
            'after_before_ratio_primary':first['after_over_before'], 'after_before_ratio_smaller_step':second['after_over_before']})
    csv_write(OUT / 'dense_fitting_table.csv', dense_rows)
    csv_write(OUT / 'corner_table.csv', corner_rows)
    csv_write(OUT / 'contribution_table.csv', rows)
    result = {'scope':protocol['scope'], 'exploratory':True, 'window_selection_uses_only_fitting_probes':True,
        'rows':rows, 'step_stability':stability,
        'fitting_perturbed_queries':protocol['expected_fitting_perturbed_queries'],
        'patched_queries':protocol['expected_patched_queries'], 'fit_seconds':lock['seconds'],
        'intervention_seconds':sum(a['seconds'] for a in audits),
        'max_rss_mib':max([lock['max_rss_mib']]+[a['max_rss_mib'] for a in audits])}
    write(OUT / 'RESULTS.json', result)
    write(OUT / 'AUDIT.json', {'passed':True, 'analytic_tests':3, 'all_windows_reselected_from_raw_fitting_arrays':True,
        'old_fit_cache_identity_checks':sum(w['native_fit_cache_identity_checks'] for w in lock['windows']),
        'fit_endpoint_replay_checks':sum(a['fit_endpoint_replay_checks'] for a in audits),
        'zero_patch_checks':sum(a['zero_checks'] for a in audits),
        'natural_state_identity_checks':sum(a['natural_state_identity_checks'] for a in audits),
        'independent_permutation_and_additivity_checks':len(rows), 'corner_energy_records':len(corner_rows),
        'inactive_anchor_null_patch_array_checks':inactive_anchor_checks,
        'heldout_response_used_to_select_windows':False, 'test_probes_disjoint_from_previous_forward_set':True})
    render(rows, dense_rows, lock['windows'])
    write_report(result, lock['windows'])
    print({'fit_queries':result['fitting_perturbed_queries'], 'patch_queries':result['patched_queries'],
        'seconds':result['fit_seconds']+result['intervention_seconds'], 'max_rss_mib':result['max_rss_mib']})


def render(rows, dense, windows):
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,window in zip(axes.flat,windows):
        curve=[r for r in dense if r['node']==window['node']]
        x=[(r['stop']-134000)/200 for r in curve]
        ax.plot(x,[r['fit_unit_response_energy'] for r in curve],color='#2870ad',lw=1.5)
        a,b=[(window[k]['stop']-134000)/200 for k in ('before','after')]
        ax.axvspan(a,b,color='#d38b32',alpha=.35,label='Fitting-selected interval')
        ax.set(title=f"Node {window['node']}",xlabel='Native batches after initial state',
            ylabel='Fitting squared response / epsilon squared',yscale='log')
    axes.flat[0].legend(fontsize=8)
    fig.delaxes(axes.flat[-1])
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'01_fitting_localization.{ext}',dpi=180)
    plt.close(fig)
    primary=[r for r in rows if r['relative_step']==.001]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    x=np.arange(len(primary))
    axes[0].bar(x-.18,[r['before_energy'] for r in primary],width=.36,label='Before',color='#708cb0')
    axes[0].bar(x+.18,[r['after_energy'] for r in primary],width=.36,label='After',color='#d38b32')
    axes[0].set(xticks=x,xticklabels=[r['node'] for r in primary],yscale='log',
        ylabel='Held-out squared response / epsilon squared',xlabel='Anchor node',title='Selected windows: held-out partner responses')
    axes[0].legend()
    positive,negative=np.zeros(len(x)),np.zeros(len(x))
    for factor,label,color in zip(FACTORS,LABELS,COLORS):
        values=np.array([100*r[factor]/max(abs(r['energy_increase']),1e-30) for r in primary])
        axes[1].barh(x,values,left=np.where(values>=0,positive,negative),label=label,color=color)
        positive+=np.maximum(values,0)
        negative+=np.minimum(values,0)
    axes[1].axvline(0,color='black',lw=.6)
    axes[1].set(yticks=x,yticklabels=[r['node'] for r in primary],
        xlabel='Signed contribution / abs(total response change) (%)',title='Three-factor symmetric decomposition')
    axes[1].legend(fontsize=8)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'02_heldout_mechanism.{ext}',dpi=180)
    plt.close(fig)


def write_report(result, windows):
    primary=[r for r in result['rows'] if r['relative_step']==.001]
    transfer_count=sum(r['energy_increase']>0 for r in primary)
    readout_count=sum(r['energy_increase']>0 and r['largest_positive_factor']=='readout_context' for r in primary)
    lines=['# Memory AGOP：响应在哪些更新区间增强，哪些状态因素参与？','',
        '状态：完成。沿用五节点、一个起点和一个检查点，属于探索性模型内部机制诊断。全部方向来自前轮锁定的Late residual子空间。','',
        f'主结果：拟合侧选出的上升区间，只有 **{transfer_count}/5** 在保留伙伴上仍然上升，另外 **{5-transfer_count}/5** 反而下降。上升案例中，读取情境是最大正贡献因素的有 **{readout_count}/{transfer_count}**。不能把拟合窗口视为所有查询共同的激活时刻；伙伴依赖和小样本选择波动仍需新案例验证。','',
        '## 1. 如何定位区间','',
        '逐原生批次扫描更新1至16之间的所有合法读取边界，仅用8个固定拟合伙伴，选择响应能量增加最大的相邻区间。锁定全部窗口后，使用另外16个保留伙伴评价；这些伙伴与前轮前向干预的伙伴不同，但它们的梯度以前已查看过。没有根据保留结果替换节点或窗口。','',
        '| 节点 | 事件行区间（零起点，左闭右开） | anchor更新次数 | 区间事件数 | 涉及anchor事件数 | 拟合响应增加 |',
        '|---|---|---|---:|---:|---:|']
    for w in windows:
        lines.append(f"| {w['node']} | [{w['before']['stop']}, {w['after']['stop']}) | {w['before']['anchor_updates']} → {w['after']['anchor_updates']} | {w['event_count']} | {w['anchor_incident_events']} | {w['fit_increase']:.6g} |")
    lines+=['','事件清单中给出原始idx、端点和时间。该窗口是在拟合探针上选出的诊断位置，不代表其中每个事件都重要，也没有完成单事件归因。原生批次为200事件，时间戳相同的读取边界被跳过并保存在PROTOCOL.json。','',
        '## 2. 保留伙伴上的真实响应','',
        '以下能量是全部8条基方向、正负扰动、16伙伴的平均平方logit变化，除以初始扰动幅度平方。数值越大表示这些方向引起的预测变化越大；不是准确率。','',
        '| 节点 | 更新前能量 | 更新后能量 | 后/前 | 总变化 | 全图memory差异增益：前→后 |',
        '|---|---:|---:|---:|---:|---|']
    for r in primary:
        ratio=f"{r['after_over_before']:.2f}×" if r['after_over_before'] is not None else 'undefined'
        lines.append(f"| {r['node']} | {r['before_energy']:.6g} | {r['after_energy']:.6g} | {ratio} | {r['energy_increase']:+.6g} | {r['whole_memory_gain_before']:.5g} → {r['whole_memory_gain_after']:.5g} |")
    increases=sum(r['energy_increase']>0 for r in primary)
    resolved=sum(r['increase_resolved'] for r in primary)
    lines+=['',f'保留伙伴响应增加：{increases}/5节点，其中增量达到原能量分辨阈值0.002平方：{resolved}/5。所有案例都保留。不要将早期很小的分母产生的大倍数视为同等强度的绝对证据。','',
        '## 3. 三因素状态交换','',
        '固定权重，交换三个因素的区间前/后版本，评价全部8种组合：anchor行中的扰动、其他节点中的扰动、读取情境。读取情境包括基准memory、last_update、查询时间和历史邻居；模型读出权重没有改变。这不是单独的attention消融。','',
        '对8种组合的响应能量做对称Shapley分解，交互项按规则分摊。下面为贡献除以总变化的绝对值；正数推动响应增加，负数抵消增加，贡献可超过100%。原始绝对贡献也完整保存在CSV。','',
        '| 节点 | anchor扰动变化 | 其他节点扰动变化 | 读取情境变化 |',
        '|---|---:|---:|---:|']
    for r in primary:
        denom=abs(r['energy_increase'])
        vals=[f'{100*r[f]/denom:+.1f}%' if denom>=.002**2 else '增量不可分辨' for f in FACTORS]
        lines.append(f"| {r['node']} | "+' | '.join(vals)+' |')
    lines+=['','这些贡献是选定方向、窗口和小扰动幅度下的模型内部干预结果；混合状态无需能由自然事件历史产生。其他节点因素包括已有扰动的传播、变换和衰减，不能直接称为新信息传播。读取情境因素包含多个变化，仍需进一步拆分，才能判断具体读取路径。','',
        '## 4. 小步长复核','',
        '| 节点 | 0.1%扰动后/前 | 0.03%扰动后/前 | 三贡献向量相对L2差异 | 最大正贡献因素一致 |',
        '|---|---:|---:|---:|---|']
    for r in result['step_stability']:
        lines.append(f"| {r['node']} | {r['after_before_ratio_primary']:.3f} | {r['after_before_ratio_smaller_step']:.3f} | {100*r['contribution_relative_l2_difference']:.2f}% | {r['largest_factor_same']} |")
    lines+=['','两个幅度全部保留；8802的三贡献向量相差约17%，其贡献大小仍有步长依赖，不能只凭最大因素一致就称为精确稳定。尺度一致性只验证当前局部干预范围，不证明大幅删改memory的效果。','',
        '## 5. 审计与边界','',
        '- 三项解析测试通过：纯读取变化、交互项/负贡献、float32自然端点恢复。',
        '- 拟合缓存一致性160项；选中端点重放一致性1360项；零状态交换160项；自然扰动端点状态精确恢复320项。',
        '- 10组分解由全部6种加入顺序独立重算，并验证加和等于真实端点能量差。anchor未参与事件的窗口中，anchor差异交换必须精确无效。全图memory能量分解、时间戳不变、模型状态恢复均检查通过。',
        '- 方向由更新8的拟合梯度事后识别，窗口又在拟合响应上选择。本轮检验的是其机制与伙伴转移，不是早期预测未来。',
        '- 未检验新时间起点或新检查点；不能把相关探针当作独立模型重复，也不能据此断言普遍的TGN机制。',
        f"- 拟合扫描{result['fitting_perturbed_queries']:,}次扰动查询，状态交换{result['patched_queries']:,}次查询；模型阶段累计{(result['fit_seconds']+result['intervention_seconds'])/60:.2f}分钟，峰值RSS {result['max_rss_mib']/1024:.2f} GiB。",'',
        '## 文件','',
        '- [逐批定位图](01_fitting_localization.png) / [PDF](01_fitting_localization.pdf)',
        '- [保留响应与机制分解图](02_heldout_mechanism.png) / [PDF](02_heldout_mechanism.pdf)',
        '- [全部拟合边界](dense_fitting_table.csv) · [全部8组合](corner_table.csv) · [贡献表](contribution_table.csv)',
        '- [结果](RESULTS.json) · [审计](AUDIT.json) · [冻结窗口](WINDOW_LOCK.json)',
        '- [方案](PLAN.md) · [协议](PROTOCOL.json) · [运行记录](RUN_RECORD.md)',
        '- 事件清单：'+ ' · '.join(f"[{w['node']}](events_{w['node']}.csv)" for w in windows),'']
    with (OUT/'REPORT.md').open('x') as file:
        file.write('\n'.join(lines))


if __name__=='__main__':
    main()
