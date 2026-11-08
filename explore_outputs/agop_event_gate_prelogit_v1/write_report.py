"""Reporting only, after the immutable selection/evaluation phases."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text())


result = load('RESULTS.json')
cases = load('CASES.json')['cases']
summary = pd.read_csv(HERE / 'summary.csv').set_index('method')
per_case = pd.read_csv(HERE / 'per_case.csv')
posthoc = []
gate_audits = []
for case in cases:
    fitted = load(f"fit/{case['id']}.json")
    raw = load(f"outcomes/{case['id']}.json")
    gate_audits.append(raw['audit'])
    values = raw['table']
    masks = [i for i in range(256) if i.bit_count() == 3]
    reference = np.asarray(fitted['reference']['r'])
    r_error = np.array([np.sum((np.asarray(values[str(i)]['r'])-reference)**2) for i in masks])
    p_error = np.array([abs(values[str(i)]['p']-fitted['reference']['p']) for i in masks])
    lookup = dict(zip(load('CASES.json')['keep3_masks'], fitted['selections']['prelogit_joint']['scores']))
    corr = lambda x, y: float(pd.Series(x).rank().corr(pd.Series(y).rank()))
    posthoc.append({'case': case['id'], 'oracle_prelogit_mask': masks[int(np.argmin(r_error))],
                    'oracle_prelogit_probability_error': float(p_error[np.argmin(r_error)]),
                    'oracle_probability_error': float(p_error.min()),
                    'true_prelogit_vs_probability_spearman': corr(r_error, p_error),
                    'prelogit_surrogate_vs_true_prelogit_spearman': corr([lookup[i] for i in masks], r_error)})
(HERE / 'POSTHOC_OBJECTIVE_DIAGNOSTIC.json').write_text(json.dumps({
    'status': 'posthoc descriptive only; no selections changed', 'cases': posthoc}, indent=2)+'\n')

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
panels = [
    (['prelogit_joint', 'probability_joint', 'recency', 'native_lrp_restricted', 'random_exact_mean'],
     ['172D AGOP', 'Probability AGOP', 'Recency', 'Restricted LRP', 'Random mean'], 'Initial selection (keep 3 of 8)'),
    (['prelogit_joint_replay8', 'probability_joint_replay8', 'random_search8', 'random_search45', 'oracle_probability'],
     ['172D + replay8', 'Probability + replay8', 'Random search8', 'Random search45', 'Oracle'],
     'Selection after true replay probes'),
]
for ax, (methods, labels, title) in zip(axes, panels):
    means = summary.loc[methods, 'probability_error'].to_numpy()
    colors = ['#bf5364', '#347bad', '#9aa6b1', '#8296a6', '#aab5a7']
    bars = ax.bar(range(len(methods)), means, color=colors, width=.65)
    for j, method in enumerate(methods):
        v = per_case[per_case.method == method].probability_error.to_numpy()
        ax.scatter(j+np.linspace(-.16, .16, len(v)), v, c='#26384b', s=17, zorder=3)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x()+bar.get_width()/2, value+.017, f'{value:.3f}', ha='center', fontsize=10)
    ax.set_xticks(range(len(labels)), labels, rotation=22, ha='right')
    ax.set_ylim(0, .82); ax.set_title(title, fontsize=13)
    ax.set_ylabel('Absolute probability error (lower is better)')
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('Real Wikipedia replay: 6 reused targets, one frozen TGN', fontsize=16)
fig.text(.5, .02, 'Bars: means; dots: individual targets. AGOP setup costs 37 replays; correction costs 8.\n'
         'Random search45 matches 37+8 subset probes. Oracle is retrospective. Not a scalable or SOTA benchmark.',
         ha='center', fontsize=10)
fig.tight_layout(rect=[0, .13, 1, .93])
for suffix in ['png', 'pdf', 'svg']:
    fig.savefig(HERE / f'comparison.{suffix}', dpi=180)
plt.close(fig)

lines = [
    '# Event-gate → 172D pre-logit AGOP：小规模试验结果', '',
    '**结论：这次试验不支持用未加权的172维pre-logit AGOP改善预测保持型事件选择。** '
    '初选时，概率输出版本在6/6个target上更好；加入真实replay校正有改善，但仍未超过本轮固定种子的随机搜索。'
    '这仅是6个复用案例、8候选事件的小规模诊断，不足以否定所有AGOP或作普遍优劣结论。', '',
    '## 实际做了什么', '',
    '- Wikipedia原生一层graph-sum TGN，冻结现有checkpoint；不训练，不改变原模型。',
    '- 三个历史cutoff各取既有列表前两个target；共6例。每例按结构和时间选8个候选，保留3个。'
    '候选池缩小，不能和先前60例或论文结果直接比较。',
    '- 输入为8个事件保留概率；输出为172维pre-logit。gate是独立Bernoulli保留事件后真实重放输出的期望。'
    '**这不是在GRU内乘一个连续message开关。** 二值gate精确对应从零memory重放保留事件，邻域也只读保留事件。',
    '- 在保留全部和8个单删上下文上计算精确顶点导数，共9个上下文，需要37个保留6–8事件的重放。'
    '这里的导数是上述多线性期望函数的导数，数值等于成对事件保留/删除差值，不是原生GRU内部的自动微分。',
    '- 计算8×8 AGOP，使用包含上下文偏移和full-history参照偏移的完整二次评分，穷举56个keep3集合。'
    '初选及每方法7个单交换候选，在读取任何keep3结果之前全部封存。',
    '- 之后每方法使用8次真实输出选择一次校正结果。**没有迭代重拟合AGOP，也没有运行RFM训练。**', '',
    '## 概率保持结果', '',
    '平均绝对概率误差，越小越好。数值0.400表示约40个百分点的差异，不是准确率。', '',
    '| 方法 | 初选 | 8次真实replay校正后 |', '|---|---:|---:|',
]
for name, label in [('prelogit_joint', '172D AGOP，9上下文，完整矩阵'),
                    ('prelogit_single_context', '172D，单上下文'),
                    ('prelogit_diagonal', '172D，对角消融'),
                    ('probability_joint', '概率输出AGOP，同9上下文'),
                    ('recency', '最近事件'), ('native_lrp_restricted', 'MemExplainer原生归因，受限候选集')]:
    lines.append(f"| {label} | {summary.loc[name,'probability_error']:.6f} | {summary.loc[name+'_replay8','probability_error']:.6f} |")
lines += ['', '| 额外参照 | 平均绝对概率误差 |', '|---|---:|']
for name, label in [('random_exact_mean', '随机集合的精确平均（56集合）'),
                    ('random_search8', '随机试8个集合，取真实结果最好者'),
                    ('random_search45', '随机试45个集合，匹配37+8次子集调用'),
                    ('oracle_probability', '全部56集合的真实最优，仅作上限参照')]:
    lines.append(f"| {label} | {summary.loc[name,'probability_error']:.6f} |")
lines += ['', '随机搜索只使用一个预先固定种子；随机8是随机45的前8个候选。'
          '这不能估计所有随机种子的均值，但已足以说明本轮没有建立AGOP的预算优势。'
          '原生LRP使用既有归因并在同一8事件池内优化，归因计算成本未重新测量。', '',
          '## 为什么172维没有帮助', '',
          f"172D主方法的平均相对pre-logit L2误差为{summary.loc['prelogit_joint','prelogit_relative_l2']:.4f}，"
          f"低于概率版的{summary.loc['probability_joint','prelogit_relative_l2']:.4f}；"
          '但最终概率误差更大。这说明保留整个表示与保留预测并不是同一个目标。', '',
          '以下是**事后描述性诊断**，没有改变选择或超参数：直接用真实pre-logit误差寻找最优keep3集合，'
          f"其平均概率误差仍为{np.mean([r['oracle_prelogit_probability_error'] for r in posthoc]):.6f}。"
          '因此即使完全消除pre-logit代理评分误差，按这个表示距离选集合也不一定保住预测。'
          '这支持本轮存在目标不匹配；并不证明所有预输出表示或所有加权度量都无效。', '',
          '| target | 初选172D误差 | 初选概率版误差 | 真实pre-logit误差与概率误差的Spearman相关 |',
          '|---|---:|---:|---:|']
for row in posthoc:
    c = int(row['case'])
    get = lambda m: float(per_case[(per_case.case == c) & (per_case.method == m)].probability_error.iloc[0])
    lines.append(f"| {c} | {get('prelogit_joint'):.6f} | {get('probability_joint'):.6f} | {row['true_prelogit_vs_probability_spearman']:.3f} |")
lines += ['', '局部代理对真实pre-logit误差的排序相关约0.779–0.985，说明并非完全没有学到表示变化。'
          '但其中3例真实表示距离与概率误差的排序相关为负。'
          '概率版也未达到真实最优；从保留6–8事件处外推到保留3事件，依旧存在大幅干预误差。', '',
          '另一个限制是候选池本身：只保留8个候选时，完整历史概率的误差可达0.798。'
          '4/6例的keep3真实最优误差仍超过0.07。候选覆盖不足与评分缺陷需要区分。'
          '全套结果见diagnostics.csv和per_case.csv。', '',
          '多上下文的概率AGOP rank分别为6、8、3、8、8、8，与本轮172D主矩阵rank相同。'
          '这也说明标量输出不意味着平均后的事件AGOP必然rank1。', '',
          '## 审计、成本与边界', '',
          f"- {6*256}个二值gate插值检查通过；最大误差{max(a['binary_256_max_error'] for a in gate_audits):.3g}。",
          f"- 54个上下文Jacobian与成对差值检查通过；最大误差{max(a['vertex_jacobian_max_error'] for a in gate_audits):.3g}。",
          '- 36个内部方向有限差分检查通过；24次原生重放重复检查通过；6个full-history cache logit核对通过。',
          '- 所有初选文件在评价前封存，评价后SHA-256未变。保留3事件的结果没有进入初始矩阵拟合。',
          f"- 拟合阶段{result['fit']['fit_seconds']:.2f}秒，枚举/审计阶段{result['audit']['seconds']:.2f}秒；"
          f"评价峰值RSS约{result['audit']['max_rss_kib']/1024**2:.2f}GiB。CPU单线程，无GPU、无训练。",
          '- 合计1536个不同二值历史的真实重放，另有24次重复验证；全枚举是诊断费用，不是可扩展算法。',
          '- 六个复用案例、一个训练不稳定的旧checkpoint、缩小的候选池；没有新holdout、显著性或SOTA声明。', '',
          '## 后续判断', '',
          '当前证据不支持直接扩大这套未加权172D方案。若继续，优先把最终预测保持作为目标，'
          '在相同真实重放预算下检验迭代代理/RFM式更新是否超过随机搜索；那属于另一个明确的候选实验，'
          '本轮没有执行。', '',
          '## 文件', '',
          '- [图](comparison.png) · [全部数值](RESULTS.json) · [逐案例](per_case.csv)',
          '- [预定协议](PROTOCOL.md) · [比较边界](COMPARABILITY_REPORT.md) · [运行脚本](run.py)',
          '- [选择封存](SELECTION_LOCK.json) · [审计](EVALUATION_AUDIT.json) · [事后目标诊断](POSTHOC_OBJECTIVE_DIAGNOSTIC.json)',
          '- [重现说明](README.md)；fit/和outcomes/保留原始数值。', '']
(HERE / 'REPORT_ZH.md').write_text('\n'.join(lines))
(HERE / 'RUN_RECORD.json').write_text(json.dumps({
    'status': 'completed_candidate_negative', 'commands': ['run.py prepare', 'run.py fit', 'run.py evaluate',
                                                          'run.py report', 'write_report.py'],
    'interpreter': '/home/chenruizhang/.conda/envs/TemGX/bin/python',
    'main_sources_locked_before_model_measurements': True,
    'posthoc_reporting_did_not_change_selections': True,
    'new_training_runs': 0, 'new_targets': 0, 'reused_targets': 6,
    'distinct_native_subset_replays': 1536, 'repeat_native_replays': 24,
    'fit_seconds': result['fit']['fit_seconds'], 'evaluation_seconds': result['audit']['seconds'],
    'implementation_note': 'Before measurements, corrected audit tensor dtype to float64 and regenerated source lock; no model results were read before this correction.',
}, indent=2)+'\n')
print('Wrote REPORT_ZH.md, comparison plots and RUN_RECORD.json.')
