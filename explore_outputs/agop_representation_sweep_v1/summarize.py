"""Reporting and explicitly descriptive diagnostics; no selection changes."""
import json
from pathlib import Path
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import networkx as nx

import run as s

H = Path(__file__).resolve().parent
LABELS = {
    'memory_pair': 'Endpoint memory (344)', 'embedding_pair': 'Node embeddings (344)',
    'preactivation': 'Before ReLU (172)', 'prelogit': 'Pre-logit (172)',
    'unit_prelogit': 'Unit pre-logit (172)', 'standardized_prelogit': 'Scaled pre-logit (172)',
    'head_components': 'Head components (172)', 'logit': 'Logit (1)',
    'probability': 'Probability (1)', 'hellinger': 'Hellinger (2)',
    'fisher_logit': 'Fisher logit (1)', 'head_mix': 'Head + isotropic (173)',
}
ZH = {'memory_pair': '端点 memory', 'embedding_pair': '节点 embedding',
      'preactivation': 'ReLU 前', 'prelogit': '原始 pre-logit',
      'unit_prelogit': '单位化 pre-logit', 'standardized_prelogit': '标准化 pre-logit',
      'head_components': '逐维 head 加权', 'logit': 'logit', 'probability': '概率',
      'hellinger': 'Hellinger 分布表示', 'fisher_logit': 'Fisher 加权 logit',
      'head_mix': 'head + 表示混合'}


def dump(name, value):
    (H/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def pairing(frame, method, comparator):
    x = frame[frame.method == method].set_index('case').probability_error
    y = frame[frame.method == comparator].set_index('case').probability_error
    delta = x-y
    return {'mean_difference': float(delta.mean()), 'wins': int((delta < -1e-12).sum()),
            'ties': int((abs(delta) <= 1e-12).sum()), 'losses': int((delta > 1e-12).sum())}


def main():
    s.verify()
    assert s.read('DEV_AUDIT.json')['pass'] and s.read('VALIDATION_AUDIT.json')['pass']
    for name in ['DEV_SELECTION_LOCK.json', 'DEV_WINNER_LOCK.json', 'VALIDATION_SELECTION_LOCK.json']:
        s.g.verify(s.read(name))
    dev = pd.read_csv(H/'dev_summary.csv', index_col='method')
    val = pd.read_csv(H/'validation_summary.csv', index_col='method')
    rows = pd.read_csv(H/'validation_per_case.csv')
    chosen = s.read('DEV_WINNER.json')['winner']
    ranking = sorted(s.METHODS, key=lambda m: (val.loc[m, 'probability_error'], m))
    perstop = rows.pivot_table(index='method', columns='stop', values='probability_error', aggfunc='mean')
    perstop.to_csv(H/'validation_by_cutoff.csv')
    rows[rows.method.isin(s.METHODS)].groupby('method')[['probability_rank_correlation',
        'representation_rank_correlation']].count().to_csv(H/'correlation_case_counts.csv')
    paired = {m: {c: pairing(rows, m, c) for c in ['prelogit', 'probability', 'random_mean']}
              for m in s.METHODS + ['logit_diagonal', 'probability_diagonal']}
    dump('PAIRED.json', paired)

    probes = []; pairs = []; real_decomposition = []; conditional = []
    for case in s.cases('validation'):
        f = np.load(H/'fit'/f"{case['id']}.npz")
        raw = dict(np.load(H/'outcomes'/f"{case['id']}.npz"))
        w = f['w']; wunit = w/np.linalg.norm(w)
        rng = np.random.default_rng(s.SEED+int(case['id']))
        u = rng.normal(size=172); u -= (u @ wunit)*wunit; u /= np.linalg.norm(u)
        length = .1*np.linalg.norm(f['ref_prelogit'])
        probes.append({'case': case['id'], 'perturbation_norm': float(length),
                       'null_logit_change': float(abs(w @ (length*u))),
                       'head_logit_change': float(abs(w @ (length*wunit))),
                       'scope': 'algebraic head inputs, not reachable histories'})
        delta = raw['prelogit'][s.g.CHOICES]-f['ref_prelogit']
        parallel = delta @ wunit
        total = np.sum(delta**2, axis=1)
        null = np.maximum(total-parallel**2, 0)
        err = abs(raw['probability'][:, 0]-f['ref_probability'][0])
        # Posthoc mechanism diagnostic only: the same added event in two
        # different two-event histories, using native outputs already evaluated.
        for i, event in enumerate(case['events']):
            contexts = [m for m in range(256) if not m & (1 << i) and m.bit_count() == 2]
            effects = [float(raw['probability'][m | (1 << i), 0]-raw['probability'][m, 0]) for m in contexts]
            lo, hi = int(np.argmin(effects)), int(np.argmax(effects))
            conditional.append({'case': case['id'], 'event': event,
                'minimum_effect': effects[lo], 'maximum_effect': effects[hi],
                'minimum_context_events': s.g.kept(contexts[lo], case['events']),
                'maximum_context_events': s.g.kept(contexts[hi], case['events']),
                'sign_flip': bool(effects[lo] < -1e-6 and effects[hi] > 1e-6),
                'two_sided_magnitude': min(abs(effects[lo]), abs(effects[hi]))})
        for i, m in enumerate(s.g.CHOICES):
            real_decomposition.append({'case': case['id'], 'mask': m,
              'representation_distance': float(np.sqrt(total[i])), 'head_distance': float(abs(parallel[i])),
              'null_distance': float(np.sqrt(null[i])), 'null_energy_fraction': float(null[i]/max(total[i], 1e-30)),
              'probability_error': float(err[m])})
        # Pair effect is measured relative to all eight, not full history.
        z = raw['logit'][:, 0]; full = z[255]
        for i in range(8):
            for j in range(i+1, 8):
                di = z[255 ^ (1 << i)]-full; dj = z[255 ^ (1 << j)]-full
                dij = z[255 ^ (1 << i) ^ (1 << j)]-full
                pairs.append({'case': case['id'], 'event_i': case['events'][i], 'event_j': case['events'][j],
                  'single_i_logit_change': float(di), 'single_j_logit_change': float(dj),
                  'joint_logit_change': float(dij), 'nonadditivity': float(dij-di-dj),
                  'cancellation_ratio': float(abs(dij)/max(abs(di)+abs(dj), 1e-12)),
                  'opposite_sign': bool(di*dj < 0),
                  'single_total_magnitude': float(abs(di)+abs(dj))})
    pd.DataFrame(probes).to_csv(H/'head_nullspace_probes.csv', index=False)
    pd.DataFrame(pairs).to_csv(H/'real_event_pair_effects.csv', index=False)
    decomp = pd.DataFrame(real_decomposition)
    decomp.to_csv(H/'real_representation_decomposition.csv', index=False)
    eligible = [p for p in pairs if p['opposite_sign'] and p['single_total_magnitude'] >= .1]
    example = min(eligible, key=lambda p: p['cancellation_ratio']) if eligible else None
    reversals = [c for c in conditional if c['sign_flip']]
    reversal_example = max(reversals, key=lambda c: c['two_sided_magnitude']) if reversals else None
    dump('CONTEXT_SIGN_DIAGNOSTIC.json', {'posthoc': True, 'tolerance': 1e-6,
         'events_tested': len(conditional), 'events_with_sign_flip': len(reversals),
         'illustrative_example': reversal_example, 'events': conditional})
    dump('MECHANISTIC_DIAGNOSTICS.json', {'posthoc_illustration_only': True,
          'max_null_logit_change': max(p['null_logit_change'] for p in probes),
          'mean_real_null_energy_fraction': float(decomp.null_energy_fraction.mean()),
          'pair_example': example})

    order = ranking
    fig, ax = plt.subplots(figsize=(11, 8))
    y = np.arange(len(order))
    ax.barh(y-.17, [val.loc[m, 'probability_error'] for m in order], .32, label='Initial, 37 calibration replays', color='#486c98')
    ax.barh(y+.17, [val.loc[m+'_replay8', 'probability_error'] for m in order], .32, label='After 8 prespecified replay probes', color='#55a696')
    ax.set_yticks(y, [LABELS[m]+(' *' if m == chosen else '') for m in order]); ax.invert_yaxis()
    for method, label, color in [('random_mean', 'Uniform random set', '#555555'),
        ('random_search8_expectation', 'Expected best of 8 random sets', '#c98c26'),
        ('random_search45_expectation', 'Expected best of 45 random sets', '#bd5064')]:
        ax.axvline(val.loc[method, 'probability_error'], label=label, color=color, linestyle='--', linewidth=1.3)
    ax.set_xlabel('Mean absolute probability error (lower is better)')
    ax.set_title('18 additional targets: 12 event-gate representations\n* selected on the previous 6 development targets')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.56, .045), ncol=2, fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(.02, .015, 'Real Wikipedia replay; 8 candidates, keep 3; one frozen TGN. Reused research queries, not a pristine holdout.', fontsize=9)
    fig.tight_layout(rect=[0, .14, 1, 1])
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(H/f'comparison.{ext}', dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 7))
    for i, m in enumerate(order):
        own = val.loc[m, 'representation_rank_correlation']; prediction = val.loc[m, 'probability_rank_correlation']
        ax.plot([own, prediction], [i, i], color='#bbbbbb', zorder=1)
        ax.scatter(own, i, s=50, color='#486c98', label='Actual representation distance' if i == 0 else None)
        ax.scatter(prediction, i, s=50, marker='D', color='#bd5064', label='Actual probability error' if i == 0 else None)
    ax.set_yticks(np.arange(len(order)), [LABELS[m] for m in order]); ax.invert_yaxis()
    ax.axvline(0, color='grey', linewidth=.8)
    ax.set_xlabel('Correlation of AGOP set scores with true replay changes (mean Spearman)')
    ax.set_title('Accurately modeling a representation does not ensure prediction relevance')
    ax.set_xlim(-.3, 1.)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2, fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(H/'meaningfulness.png', dpi=170); plt.close(fig)

    if reversal_example:
        q = reversal_example
        example_case = next(c for c in s.cases('validation') if c['id'] == q['case'])
        event_ids = set(q['minimum_context_events']+q['maximum_context_events']+[q['event'], example_case['event']])
        data = pd.read_csv(s.g.PARENT/'data/ml_wikipedia.csv')
        data = data[data.idx.isin(event_ids)].sort_values('ts')
        data.to_csv(H/'context_example_source_events.csv', index=False)
        graph = nx.MultiDiGraph()
        for row in data.itertuples():
            graph.add_node(str(row.u), role='source')
            graph.add_node(str(row.i), role='destination')
            graph.add_edge(str(row.u), str(row.i), key=str(row.idx), event_id=int(row.idx),
                           timestamp=float(row.ts), is_query=bool(row.idx == example_case['event']))
        nx.write_graphml(graph, H/'context_example.graphml')
        outcomes = dict(np.load(H/'outcomes'/f"{q['case']}.npz"))
        effects = []
        fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
        origin = float(data.ts.min())
        event_time = float(data[data.idx == q['event']].iloc[0].ts)
        for ax, label, context in zip(axes, ['History A', 'History B'],
                [q['maximum_context_events'], q['minimum_context_events']]):
            mask = sum(1 << example_case['events'].index(e) for e in context)
            added = mask | (1 << example_case['events'].index(q['event']))
            before, after = float(outcomes['probability'][mask, 0]), float(outcomes['probability'][added, 0])
            effects.append({'history': label, 'context': context, 'mask_before': mask, 'mask_after': added,
                           'probability_before': before, 'probability_after': after,
                           'layer_change_l2': {k: float(np.linalg.norm(outcomes[k][added]-outcomes[k][mask])) for k in s.KEYS}})
            ax.axhline(0, color='#dddddd', zorder=0)
            for e in context:
                timestamp = float(data[data.idx == e].iloc[0].ts)
                x = (timestamp-origin)/3600
                ax.scatter(x, 0, color='#486c98', s=80, zorder=3)
                ax.annotate(str(e), (x, 0), xytext=(0, -24 if e == context[0] or abs(timestamp-event_time) < 1200 else 16),
                            textcoords='offset points', ha='center', fontsize=10)
            x = (event_time-origin)/3600
            ax.scatter(x, 0, color='#d47c28', marker='*', s=220, zorder=3)
            ax.annotate(f"Add event {q['event']}", (x, 0), xytext=(-25, 22),
                        textcoords='offset points', ha='center', color='#a8520d', fontsize=10)
            ax.set_title(f'{label}: p = {before:.4f} -> {after:.4f}  (change {after-before:+.4f})', loc='left', fontsize=11)
            ax.set_ylim(-1, 1); ax.set_yticks([]); ax.spines[['top', 'right', 'left']].set_visible(False)
        history = data[data.idx != example_case['event']]
        axes[-1].set_xlim(-.4, (float(history.ts.max())-origin)/3600+.4)
        axes[-1].set_xlabel(f'Hours after dataset timestamp {origin:.0f}; source event timestamps preserved in CSV')
        uv = history[['u', 'i']].drop_duplicates().values.tolist()
        fig.suptitle(f"Same event, opposite effects; real node pair(s): {uv}\nQuery {q['case']}; native replay, all other events deleted", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, .88]); fig.savefig(H/'context_sign_example.png', dpi=170); plt.close(fig)
        dump('CONTEXT_EXAMPLE.json', {'posthoc': True, 'case': example_case, 'added_event': q['event'],
             'histories': effects, 'graph_nodes': graph.number_of_nodes(), 'graph_events_including_query': graph.number_of_edges(),
             'graph_edge_orientation': 'dataset source -> destination; model memory/messages and neighbors use both endpoints'})

    dims = s.read(f"fit/{s.cases('validation')[0]['id']}.json")['geometry']
    lines = ['# AGOP representation sweep：真实事件删除结果', '',
      f'开发集预选：**{ZH[chosen]}**。额外18例中，12个完整矩阵版本按初选概率误差排名第一的是 '
      f'**{ZH[ranking[0]]}**。后者是看完验证表后的描述性排名；没有据此重新调参。', '',
      '这里 meaningful 指“事件几何对当前预测有用”，不是节点语义或跨任务迁移质量。', '',
      '## 全部12种定义', '',
      '平均绝对概率误差越小越好；相关系数是集合评分与真实概率误差的平均Spearman，越大越好。', '',
      '常数评分／常数误差的相关性未定义，不填零；有效案例数另存correlation_case_counts.csv。', '',
      '| 输出／度量 | 维度 | 开发集初选 | 额外18例初选 | +8 replay | 概率影响相关 |',
      '|---|---:|---:|---:|---:|---:|']
    for m in order:
        lines.append(f"| {ZH[m]}{'（预选）' if m == chosen else ''} | {dims[m]['output_dim']} | {dev.loc[m, 'probability_error']:.4f} | {val.loc[m, 'probability_error']:.4f} | {val.loc[m+'_replay8', 'probability_error']:.4f} | {val.loc[m, 'probability_rank_correlation']:.3f} |")
    lines += ['', '## 对照与消融', '', '| 方法 | 额外18例平均概率误差 |', '|---|---:|']
    for m in ['logit_diagonal', 'probability_diagonal', 'logit_diagonal_replay8', 'probability_diagonal_replay8',
              'recency', 'recency_replay8', 'native_lrp_restricted', 'native_lrp_restricted_replay8',
              'random_mean', 'random_search8_expectation', 'random_search45_expectation', 'oracle_probability']:
        lines.append(f"| {m} | {val.loc[m, 'probability_error']:.4f} |")
    p = paired[chosen]['prelogit']
    lines += ['', f"预选方案相对原始pre-logit：{p['wins']}胜／{p['ties']}平／{p['losses']}负，平均误差差值 {p['mean_difference']:+.4f}。",
      '', f"预算结论：概率版37次校准+8次校正后误差{val.loc['probability_replay8', 'probability_error']:.4f}；随机45次的精确期望为{val.loc['random_search45_expectation', 'probability_error']:.4f}。因此尚未建立同预算优势。随机45已覆盖56个可选集合中的大部分，这个小池不是可扩展性测试。",
      '', '## 实际定义和审计', '',
      '- 输入8个事件保留概率。输出为真实二值事件重放的表示取期望；J为d×8，A为8×8。不是原生GRU内的连续gate。',
      '- 9个近全保留上下文，用37个保留6–8事件的历史拟合；保留3事件的结果不进入初选。每个split所有选择先封存。',
      '- Fisher版本使用上下文p(1-p)加权logit pullback；Hellinger版本对每次真实输出变换后取期望，二者不是同一个函数。',
      '- 使用完整上下文偏移和full-history参考偏移；集合评分不只是delta^T A delta。',
      '- 对角消融保留原线性项，只去除二次项的事件交叉项；它是评分消融，不保证每个分数非负。',
      '- 源码哈希、两阶段选择封存、decoder输出、head pullback、旋转不变性、每种表示的梯度／有限差分与重复重放检查均通过。',
      '- 每种AGOP初选成本37次历史重放；校正再用8次。随机45匹配37+8次子集调用；随机8成本更低。全枚举只用于审计和评估。',
      '- 本轮tie-break按mask整数；上一轮按事件列表字典序。同分的最近事件校正候选可能不同，不能把该差异解释成方法改进。',
      '', '## 表示与预测为什么可能脱节', '',
      '最后一层z=w^T h+b。完整head度量的AGOP为J_h^T ww^T J_h，精确等于logit AGOP；172维写法并不增加独立预测信息。逐维head加权用的是diag(w²)，因此保留了不同的几何，不能混称。', '',
      f"实际56个候选集合的表示变化中，平均{100*decomp.null_energy_fraction.mean():.2f}%的平方范数位于最终head的正交空间。这个分量本身不会改变线性logit，但不能据此称它对其他任务无用。", '',
      f"等范数的人工head输入扰动检查中，正交方向最大logit变化仅{max(p['null_logit_change'] for p in probes):.2e}。这些是代数探针，未声称能由真实事件达到；真实事件分解另存CSV。"]
    if example:
        lines += ['', '## 一个真实事件配对例子（事后挑选，用于说明）', '',
          f"target {example['case']}，删事件{example['event_i']}和{example['event_j']}，相对8事件基准的单删logit变化分别为{example['single_i_logit_change']:+.4f}、{example['single_j_logit_change']:+.4f}；同时删的变化为{example['joint_logit_change']:+.4f}。",
          '这说明事件影响可以相互抵消。A的非对角项描述局部输出变化方向的对齐，不等于因果协同；完整删除的非加性另外由真实replay测量。']
    if reversal_example:
        q = reversal_example
        lines += ['', '## 同一事件可以改变作用方向（追加的事后机制诊断）', '',
          f"在18×8={len(conditional)}个target-event配对中，{len(reversals)}个在不同的双事件背景下出现加入效应符号翻转（阈值1e-6）。背景的事件数固定为2。", '',
          f"例：target {q['case']}的事件{q['event']}，在背景{q['maximum_context_events']}中加入，使概率变化{q['maximum_effect']:+.4f}；在背景{q['minimum_context_events']}中加入，使概率变化{q['minimum_effect']:+.4f}。",
          '数据均来自已完成的真实重放。这是看完结果后追加的描述性检查，不参与候选选择或证明新方法更优；它支持进一步检验历史上下文如何影响AGOP。详见CONTEXT_SIGN_DIAGNOSTIC.json。']
        lines += ['', '[真实时间线](context_sign_example.png) · [原始事件行CSV](context_example_source_events.csv) · [NetworkX多重事件图GraphML](context_example.graphml)。图的边方向表示数据中的source→destination，模型实际更新两端memory并双向查邻域。']
        for e in effects:
            if graph.number_of_nodes() == 2 and e['layer_change_l2']['memory_pair'] == 0 and abs(e['probability_after']-e['probability_before']) > 1e-6:
                lines += ['', f"更具体地，{e['history']}中两端memory完全相同，但embedding的L2变化为{e['layer_change_l2']['embedding_pair']:.4f}，预测概率变化{e['probability_after']-e['probability_before']:+.4f}。这些历史只涉及这两个节点，其余memory为零，因此这里的变化来自邻域读取路径。只用memory输出会漏掉这个事件效应。",
                  '该现象保留原生100事件batch和last消息聚合语义；不能直接推广到逐事件更新的另一种实现。']
    lines += ['', '## 边界', '',
      '6个开发案例已看过，18个额外案例只对上次gate实验未见、在先前memory研究里用过。三组历史共享、单数据集、旧checkpoint训练不稳定、只选8个候选；没有显著性、可迁移representation、预测准确率或SOTA结论。',
      '验证表第一名是探索性排名；开发集预选候选才是事先固定的检查对象。只做一轮真实replay校正，没有训练RFM或反复优化AGOP。', '',
      '## 复现与原始数据', '',
      '- [比较图](comparison.png) · [表示忠实度与预测相关性](meaningfulness.png)',
      '- [逐案例结果](validation_per_case.csv) · [每历史cutoff结果](validation_by_cutoff.csv) · [配对比较](PAIRED.json)',
      '- [真实事件配对](real_event_pair_effects.csv) · [真实表示分解](real_representation_decomposition.csv)',
      '- [协议](PROTOCOL.md) · [运行脚本](run.py) · [复现说明](README.md)',
      '- fit/*.npz保存37个校准历史（未访问位置为NaN）、各层输出和参考值；outcomes/*.npz保存全部256个真实历史。fit/*.json保存每个AGOP矩阵、谱、评分和选择。',
      '', '理论背景仅作定义来源：[AGOP/RFM原论文](https://arxiv.org/abs/2212.13881)、[RFM线性理论](https://arxiv.org/abs/2401.04553)、[Hellinger信息](https://pmc.ncbi.nlm.nih.gov/articles/PMC9954804/)。本任务中的门控构造和有效性由本实验单独检验，不由这些论文保证。']
    (H/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    dump('RESULTS.json', {'dev_selected': chosen, 'validation_descriptive_ranking': ranking,
         'initial_validation_errors': {m: float(val.loc[m, 'probability_error']) for m in s.METHODS},
         'dev_selected_vs_prelogit': paired[chosen]['prelogit'],
         'dev_selected_vs_random': paired[chosen]['random_mean'],
         'source_and_selection_locks_verified': True, 'all_audits_pass': True})
    dump('RUN_RECORD.json', {'training': False, 'cases': 24, 'representations': 12,
          'calibration_replays': 24*37, 'unique_native_history_replays': 24*256,
          'repeated_replays': 24*4, 'full_history_references': 'existing memory caches',
          'phases': {x: s.read(x) if 'AUDIT' not in x else {k: v for k, v in s.read(x).items() if k != 'cases'}
                     for x in ['DEV_AUDIT.json', 'VALIDATION_AUDIT.json']}})
    print(json.dumps(s.read('RESULTS.json'), indent=2))


if __name__ == '__main__':
    main()
