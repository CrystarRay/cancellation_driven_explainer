"""Stage-separated reporting. Never feeds new choices back into frozen fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import run as r
import features as f

H = Path(__file__).resolve().parent
INPUT_LABEL = {
    'pending_message': 'Pending message', 'pre_update_memory': 'Pre-update memory',
    'query_memory': 'Query-time memory', 'pre_encoder': 'Pre-encoder reads',
    'encoder_fusion': 'Encoder fusion input', 'embedding': 'Decoder input / embeddings',
    'preactivation': 'Decoder preactivation', 'prelogit': 'Pre-logit',
}
ZH = {'pending_message': '端点待更新消息', 'pre_update_memory': '端点更新前memory',
      'query_memory': '查询时memory', 'pre_encoder': 'pre-encoder特征',
      'encoder_fusion': '编码器fusion输入', 'embedding': '节点embedding／decoder输入',
      'preactivation': 'decoder激活前', 'prelogit': 'pre-logit'}
OUTPUT_LABEL = {'updated_memory': 'Updated memory', 'neighbor_sum': 'Neighbor sum',
                'embedding': 'Embedding', 'preactivation': 'Preactivation',
                'prelogit': 'Pre-logit', 'logit': 'Logit', 'probability': 'Probability'}


def heatmap(frame, column, title, filename, percentage=False, reverse=False):
    inputs = list(f.OUTPUTS); outputs = list(OUTPUT_LABEL)
    matrix = np.full((len(inputs), len(outputs)), np.nan)
    for i, cut in enumerate(inputs):
        for j, out in enumerate(outputs):
            rows = frame[(frame.input == cut) & (frame.output == out)]
            if len(rows):
                matrix[i, j] = rows[column].mean()*(100 if percentage else 1)
    fig, ax = plt.subplots(figsize=(11, 6))
    masked = np.ma.masked_invalid(matrix)
    cmap = plt.get_cmap('viridis_r' if reverse else 'viridis').copy(); cmap.set_bad('#eeeeee')
    im = ax.imshow(masked, cmap=cmap, aspect='auto')
    for i in range(len(inputs)):
        for j in range(len(outputs)):
            if np.isfinite(matrix[i, j]):
                color = 'black' if im.norm(matrix[i, j]) > .55 and not reverse or im.norm(matrix[i, j]) < .45 and reverse else 'white'
                ax.text(j, i, f'{matrix[i,j]:.1f}' if percentage else f'{matrix[i,j]:.3f}', ha='center', va='center', fontsize=9, color=color)
    ax.set_xticks(range(len(outputs)), [OUTPUT_LABEL[o] for o in outputs], rotation=25, ha='right')
    ax.set_yticks(range(len(inputs)), [INPUT_LABEL[i] for i in inputs])
    ax.set_xlabel('Output differentiated'); ax.set_ylabel('Input feature tensor')
    ax.set_title(title); fig.colorbar(im, ax=ax, shrink=.75)
    fig.tight_layout()
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(H/(filename+'.'+ext), dpi=170)
    plt.close(fig)


def stage1():
    r.verify(); r.verify('GEOMETRY_LOCK.json')
    frame = pd.read_csv(H/'geometry_per_case.csv')
    summary = frame.groupby(['input', 'output']).mean(numeric_only=True)
    heatmap(frame, 'held_probability_capture', 'Stage 1: held probability-gradient energy captured by top4 AGOP modes (%)', 'geometry_probability_capture', True)
    heatmap(frame, 'held_own_capture', 'Stage 1: held same-output Jacobian energy captured by top4 modes (%)', 'geometry_own_capture', True)
    fig, ax = plt.subplots(figsize=(16, 3.5)); ax.set_xlim(-1, 17); ax.set_ylim(-1.2, 3.3); ax.axis('off')
    boxes = {'message': (0, 2, 'Pending messages\n2 x 688'),
             'old': (0, 0, 'Pre-update memory\n2 x 172'),
             'memory': (2.3, 1, 'GRU / query memory\nR x 172'),
             'pre': (4.6, 1, 'Pre-encoder reads\n11,008'),
             'fusion': (6.9, 1, 'Encoder fusion\n2 x 516'),
             'emb': (9.2, 1, 'Pair embeddings\n2 x 172'),
             'activation': (11.5, 1, 'Decoder fc1\n172'),
             'h': (13.8, 1, 'ReLU / pre-logit\n172'),
             'p': (16, 1, 'Logit -> probability\n1 -> 1'),
             'edge': (4.6, 2.7, 'Edge + encoded time\nNeighbor sampling')}
    for key, (x, y, label) in boxes.items():
        ax.add_patch(FancyBboxPatch((x-.95, y-.33), 1.9, .66, boxstyle='round,pad=.05',
                     facecolor='#e5eff5' if key not in ['p', 'edge'] else '#f1eadb', edgecolor='#66849b'))
        ax.text(x, y, label, ha='center', va='center', fontsize=8)
    edges = [('message','memory'), ('old','memory'), ('memory','pre'), ('edge','pre'),
             ('pre','fusion'), ('fusion','emb'), ('emb','activation'), ('activation','h'), ('h','p')]
    for a, b in edges:
        xa, ya, _ = boxes[a]; xb, yb, _ = boxes[b]
        start, end = ((xa+.98, ya), (xb-.98, yb)) if xa != xb else ((xa, ya-.37), (xb, yb+.37))
        ax.annotate('', xy=end, xytext=start, arrowprops={'arrowstyle':'->', 'color':'#536675'})
    ax.text(8, -.8, 'Actual tensor cuts. R = candidate-support nodes. GRU interventions cover the final pending update at the query endpoints.', ha='center', fontsize=9)
    fig.tight_layout()
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(H/('model_locations.'+ext), dpi=170)
    plt.close(fig)
    lines = ['# 阶段一：模型内部32组feature-to-feature AGOP', '',
      '**本阶段只评价内部特征几何；尚未运行事件选择评价。** 输入不是event gate。', '',
      '18个查询，8个输入位置，32组可达输出。每个查询用5个真实历史产生的特征状态拟合，4个未参与拟合的特征状态检查迁移；partial cut的其他路径固定为8事件背景。', '',
      '固定top4子空间预算，数值正秩不足4时不补任意方向。共同预测指标是这些方向能保留多少“输出概率对同一个输入特征”的梯度能量。自身覆盖率衡量对应输出的Jacobian能量。两者都不是准确率或事件选择成绩。', '',
      '| Input | Output | 输入维度 | 输出维度 | 自身梯度覆盖% | 概率梯度覆盖% | 对角基概率覆盖% | FD通过/18 |',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    for cut, outputs in f.OUTPUTS.items():
        for out in outputs:
            sub = frame[(frame.input == cut) & (frame.output == out)]
            dim = str(int(sub.input_dim.iloc[0])) if sub.input_dim.nunique() == 1 else f'{int(sub.input_dim.min())}–{int(sub.input_dim.max())}'
            vals = sub.mean(numeric_only=True)
            lines.append(f"| {ZH[cut]} | {out} | {dim} | {int(sub.output_dim.iloc[0])} | {100*vals.held_own_capture:.2f} | {100*vals.held_probability_capture:.2f} | {100*vals.diagonal_probability_capture:.2f} | {int(sub.fd_pass.sum())}/18 |")
    q = frame[(frame.input == 'pre_encoder') & (frame.output == 'prelogit')]
    lines += ['', '## 用户提出的具体组合', '',
      f"pre-logit wrt pre-encoder：原始Jacobian为172×11008，AGOP为11008×11008；top4方向的平均自身覆盖率为{100*q.held_own_capture.mean():.2f}%，概率梯度覆盖率为{100*q.held_probability_capture.mean():.2f}%。这些是实际模型内部的导数。", '',
      'graph-sum在线性邻居变换后求和，因此10个邻居slot的Jacobian块相同。采用精确正交sum坐标把算子存成1720维，保留完整非对角信息；原始11008维输入、前向值和lift后的梯度均核对。', '',
      '## 如何解释比较', '',
      '- 先固定input看不同output；不同输入空间的梯度能量单位不同，不能用trace大小选全局赢家。',
      '- 靠近最终head时，logit对pre-logit只有固定线性方向，容易获得100%覆盖。这是代数对照，不证明上游表示没有价值。',
      '- GRU两类输入只覆盖目标两端的最后pending update，不是所有过去更新的全程反向传播。query-memory输入覆盖本候选池所有节点。',
      '- 候选之外路径固定的局部特征干预，不保证每个扰动后的状态能由真实历史产生。',
      '- 同一top4预算下的随机子空间精确期望覆盖率、实际有效rank、局部扰动误差、每个FD步长的结果均保留在geometry_per_case.csv及geometry/*.json。',
      '- 原生graph-sum没有在这条前向里使用padding mask，本实验保留该语义。部分输入坐标（例如padding memory、根节点零时间编码）不会被真实事件删除改变；这也是必须继续验证事件映射的原因。', '',
      '## 审计', '',
      f"原生前向最大差异{frame.native_parity_max_error.max():.3e}；32×18={len(frame)}组中，{int(frame.fd_pass.sum())}组通过两个预定步长检查；最大特征向量残差{frame.eigen_residual.max():.3e}。",
      '不通过或零敏感度的项不会被静默删除；未定义覆盖率在CSV中保留为空。', '',
      '[模型位置图](model_locations.png) · [共同预测覆盖图](geometry_probability_capture.png) · [自身覆盖图](geometry_own_capture.png) · [逐案例数据](geometry_per_case.csv)', '',
      '阶段二继续全部32对，不根据这张表追选有利组合。阶段一文件随后封存。']
    (H/'STAGE1_REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    paths = [H/'STAGE1_REPORT_ZH.md', H/'geometry_probability_capture.png', H/'geometry_own_capture.png', H/'GEOMETRY_LOCK.json']
    r.save('STAGE1_REPORT_LOCK.json', r.lock(paths, event_selection_not_started=True))
    print(summary[['held_own_capture', 'held_probability_capture', 'fd_pass']].to_string())


def pair(frame, method, other):
    a = frame[frame.method == method].set_index('case').probability_error
    b = frame[frame.method == other].set_index('case').probability_error
    d = a-b
    return {'difference': float(d.mean()), 'wins': int((d < -1e-12).sum()),
            'ties': int((abs(d) <= 1e-12).sum()), 'losses': int((d > 1e-12).sum())}


def final():
    for name in ['SOURCE_LOCK.json', 'GEOMETRY_LOCK.json', 'STAGE1_REPORT_LOCK.json', 'SELECTION_LOCK.json', 'DEV_WINNER_LOCK.json']:
        r.verify(name)
    val = pd.read_csv(H/'validation_summary.csv', index_col='method')
    dev = pd.read_csv(H/'dev_summary.csv', index_col='method')
    rows = pd.read_csv(H/'validation_per_case.csv')
    geom = pd.read_csv(H/'geometry_per_case.csv')
    winner = r.read('DEV_WINNER.json')['winner']
    full = val.loc[r.METHODS].sort_values('probability_error')
    # Descriptive audits only: never feed outcomes back into sealed choices.
    coverage = []; fidelity = []
    for case in r.all_cases('validation'):
        _, ref = r.load_states(case)
        table = np.load(H/'outcomes'/f"{case['id']}.npz")
        error = abs(table['probability'][:, 0]-ref['probability'][0])
        coverage.append({'case': case['id'], 'full8_probability_error': float(error[255]),
                         'oracle_keep3_probability_error': float(error[r.CHOICES].min())})
        selections = r.read(f"selections/{case['id']}.json")['selections']
        for method in r.METHODS:
            mask = selections[method]['initial']
            record = {'case': case['id'], 'method': method}
            for target in f.OUT_KEYS:
                d = table[target][mask]-ref[target]
                record[target+'_mse'] = float(np.mean(d*d))
            fidelity.append(record)
    pd.DataFrame(coverage).to_csv(H/'candidate_coverage.csv', index=False)
    pd.DataFrame(fidelity).to_csv(H/'selection_output_fidelity_per_case.csv', index=False)
    fidelity_summary = pd.DataFrame(fidelity).groupby('method').mean(numeric_only=True)
    fidelity_summary.to_csv(H/'selection_output_fidelity.csv')
    timing = {name: r.read(name)['seconds'] for name in ['GEOMETRY_LOCK.json', 'SELECTION_LOCK.json',
              'DEV_EVALUATION.json', 'VALIDATION_EVALUATION.json']}
    audit = {'stage_seconds': timing, 'total_stage_seconds': sum(timing.values()),
             'peak_rss_kib': max(r.read(n)['max_rss_kib'] for n in ['GEOMETRY_LOCK.json',
                                 'DEV_EVALUATION.json', 'VALIDATION_EVALUATION.json']),
             'native_history_outputs': 18*256, 'additional_repeat_replays': 18*4,
             'repeat_max_error': max(x['repeat_max_error'] for n in ['DEV_EVALUATION.json',
                                     'VALIDATION_EVALUATION.json'] for x in r.read(n)['audits']),
             'mean_full8_probability_error': float(pd.DataFrame(coverage).full8_probability_error.mean()),
             'mean_oracle_keep3_probability_error': float(pd.DataFrame(coverage).oracle_keep3_probability_error.mean()),
             'timing_scope': 'Measured geometry, selection and native evaluation stages; excludes prior model training, cached full-history references/LRP, report generation and setup.'}
    r.save('EXECUTION_AUDIT.json', audit)
    out = []
    for method in r.METHODS:
        cut, target = method.split('--')
        out.append({'input': cut, 'output': target, 'probability_error': val.loc[method, 'probability_error']})
    heatmap(pd.DataFrame(out), 'probability_error', 'Stage 2: native event selection on 9 validation queries (lower is better)', 'event_selection', reverse=True)
    rows.pivot_table(index='method', columns='stop', values='probability_error', aggfunc='mean').to_csv(H/'validation_by_cutoff.csv')
    comparisons = {m: {c: pair(rows, m, c) for c in ['recency', 'native_lrp_restricted', 'random_mean', winner]}
                   for m in r.METHODS}
    r.save('PAIRED.json', comparisons)
    stage_link = geom.groupby('method')[['held_probability_capture', 'held_own_capture']].mean().join(full)
    stage_link.to_csv(H/'geometry_and_selection.csv')
    lines = ['# 模型层间AGOP：先特征几何，再事件选择', '',
      '**完成8个真实输入位置×可达输出的32组AGOP；没有把输入固定为事件gate。**', '',
      '先完成并封存[阶段一报告](STAGE1_REPORT_ZH.md)，之后才构造与评价事件选择。模型、梯度、事件映射、选择和评价的源文件与结果都有哈希锁。', '',
      '18个查询：每个cutoff3个开发、3个验证，共9+9。均未参加之前24例gate sweep，但在更早的memory研究中出现过。每例8事件保留3个，评价时从零memory真实重放，邻域也删除未保留事件。', '',
      f"开发集事先选中的完整metric组合：**{winner}**。其验证平均概率误差为**{val.loc[winner, 'probability_error']:.6f}**。验证表按初选误差的描述性第一名为**{full.index[0]}**；未据此回头调参。", '',
      '## 结果解读', '',
      '输入位置确实重要：固定输出pre-logit，top4在pre-encoder空间覆盖59.09%的未参与拟合状态的概率梯度能量，而在decoder输入embedding空间为11.39%。这比较的是各自输入空间中的局部敏感度覆盖，不是跨任务语义质量。', '',
      f"固定输入pre-encoder，输出pre-logit的事件选择保留了更好的pre-logit表示（MSE {fidelity_summary.loc['pre_encoder--prelogit', 'prelogit_mse']:.3f}），输出logit的对应MSE为{fidelity_summary.loc['pre_encoder--logit', 'prelogit_mse']:.3f}；但后者的概率误差更低。两种output优化目标有实际差异，不能只凭概率评价否定172维output。", '',
      f"初选概率误差最低的pre-encoder→logit／probability为{val.loc['pre_encoder--logit', 'probability_error']:.4f}；随机真实replay搜索8次为{val.loc['random_search8', 'probability_error']:.4f}。开发预选组合加8次replay后为{val.loc[winner+'__replay8', 'probability_error']:.4f}，随机搜索17次为{val.loc['random_search17', 'probability_error']:.4f}。目前不足以声称AGOP具有稳定的计算成本优势。", '',
      '## 全部32组事件选择结果', '',
      '均为与完整历史预测的平均绝对概率差，越低越好。完整metric、top4投影和对角消融使用相同singleton特征映射；“+8”是额外8次事先规定的真实replay选择，不是重新拟合AGOP。', '',
      '| Input | Output | 开发初选 | 验证初选 | top4 | diagonal | +8 replay |',
      '|---|---|---:|---:|---:|---:|---:|']
    for cut, outputs in f.OUTPUTS.items():
        for target in outputs:
            m = cut+'--'+target
            lines.append(f"| {ZH[cut]} | {target} | {dev.loc[m, 'probability_error']:.4f} | {val.loc[m, 'probability_error']:.4f} | {val.loc[m+'__top4', 'probability_error']:.4f} | {val.loc[m+'__diagonal', 'probability_error']:.4f} | {val.loc[m+'__replay8', 'probability_error']:.4f} |")
    lines += ['', '## 对照', '', '| 方法 | 验证平均概率误差 |', '|---|---:|']
    for m in ['recency', 'native_lrp_restricted', 'random_mean', 'random_search8', 'random_search17', 'oracle']:
        lines.append(f"| {m} | {val.loc[m, 'probability_error']:.6f} |")
    lines += ['', '每个输入cut的singleton映射需要9次真实历史重放；AGOP还需要反向计算，partial cut还需要固定输入的侧路径前向。random17只匹配9+8次子集重放数，没有替AGOP免去其他成本。', '',
      '## 用户提出的组合', '']
    q = 'pre_encoder--prelogit'; g = geom[geom.method == q]
    lines += [f"**pre-logit wrt pre-encoder features**：J=172×11008，M=11008×11008（精确sum坐标以1720维存储）。平均top4自身梯度覆盖{100*g.held_own_capture.mean():.2f}%，概率梯度覆盖{100*g.held_probability_capture.mean():.2f}%。验证事件初选误差{val.loc[q, 'probability_error']:.6f}，top4选择误差{val.loc[q+'__top4', 'probability_error']:.6f}，真实replay校正后{val.loc[q+'__replay8', 'probability_error']:.6f}。", '',
      'AGOP在feature坐标中定义。把删除一个事件后的真实输入特征差dx_e作为映射，再对删除集合的合成特征变化评分；不是先构造event gate Jacobian再换名字。', '',
      '## 侧路径消融', '', '| Input | Output | 补侧路径 | 不补侧路径 |', '|---|---|---:|---:|']
    for cut in f.OUTPUTS:
        if cut in f.PARTIAL:
            for target in f.OUTPUTS[cut]:
                m = cut+'--'+target
                lines.append(f"| {ZH[cut]} | {target} | {val.loc[m, 'probability_error']:.4f} | {val.loc[m+'__without_side', 'probability_error']:.4f} |")
    lines += ['', '这个消融区分feature AGOP本身与从feature到event的映射。补偿包括邻域、其他节点状态和更新存在性等路径，但各singleton效应相加仍是近似，不能保证大规模删除准确。', '',
      '## 解释边界', '',
      '- 这是层间特征敏感度和当前目标预测保持实验，不是跨任务语义representation或预测准确率实验。',
      '- GRU输入是两端最后一次pending update；没有对全部早期消息逐次反向传播。其他状态在局部导数中固定，在事件映射中单独补偿。',
      '- pre-logit→logit只有一个固定线性方向，几何覆盖容易达到100%；必须和事件结果分开看。',
      '- pre-encoder的完整输入为11008维，保存的是可恢复完整AGOP的因子及精确正交坐标变换，不是只保存对角或8×8事件矩阵。',
      '- 单一训练不稳定的旧checkpoint、18个复用研究查询、三个共享历史cutoff、8事件池。验证表第一名是描述性结果；只有开发预选者是预先选定的检查对象。',
      '- 保留原生100事件批次、last消息聚合、graph-sum padding行为；没有为提高结果而修改原模型。', '',
      '## 证据与复现', '',
      '[阶段一全部数值](geometry_per_case.csv) · [阶段一预测敏感度图](geometry_probability_capture.png) · [事件选择图](event_selection.png)', '',
      '[逐查询结果](validation_per_case.csv) · [cutoff分组](validation_by_cutoff.csv) · [配对比较](PAIRED.json) · [协议](PROTOCOL.md) · [README](README.md)', '',
      'geometry/*.npz保存每个input/output的5个实际Jacobian因子、输出值和top4特征向量；states/*.npz保存原始层输入、全历史参考输出及状态；selections/*.json保存完整矩阵映射、所有集合评分和封存选择；outcomes/*.npz保存256种真实事件历史输出。', '',
      '原始AGOP定义背景：https://arxiv.org/abs/2212.13881；原生模型／解释器参照：https://arxiv.org/abs/2607.07716。本轮不声称RFM训练、方法新颖性或SOTA。']
    lines += ['', '## 补充审计与评价边界', '',
      f"保留全部8个候选事件时，与完整历史的平均概率差已经是{audit['mean_full8_probability_error']:.6f}；穷举keep3的oracle为{audit['mean_oracle_keep3_probability_error']:.6f}。这里从零memory重放小事件集，并非在完整历史中仅删除5个事件。", '',
      '上表统一评价概率保持，不代表全部内部表示都更好。[各方法选择后全部输出的MSE](selection_output_fidelity.csv)是描述性补充；只能在同一输出列内比较，不能跨量纲排名。', '',
      'selections中的mapped_event_metric只含feature变化经Jacobian传播的二次项；partial cut的侧路径补偿包含在集合scores中。对角消融仅移除feature二次交叉项并保留原仿射项，因此不保证是非负完整距离。', '',
      '各cut复用同一批历史重放；原生LRP使用之前保存的解释，本轮没有重测其生成成本。', '',
      f"四个计算阶段合计{audit['total_stage_seconds']:.1f}秒，峰值RSS {audit['peak_rss_kib']/1024**2:.2f} GiB；保存4608种原生历史输出，另做72次重复replay，最大差异{audit['repeat_max_error']:.3e}。计时不含旧checkpoint训练、旧全历史参考／LRP及报告生成。详见[运行审计](EXECUTION_AUDIT.json)。"]
    (H/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    stats = {'dev_selected': winner, 'validation_descriptive_best': full.index[0],
             'dev_selected_error': float(val.loc[winner, 'probability_error']),
             'requested_pair_error': float(val.loc[q, 'probability_error']),
             'validation_full_ranking': full.probability_error.to_dict(),
             'requested_pair_stage1_probability_capture': float(g.held_probability_capture.mean()),
             'all_selection_locks_verified': True,
             'finite_difference_passes': int(geom.fd_pass.sum()), 'pair_cases': len(geom)}
    r.save('RESULTS.json', stats)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['stage1', 'final'])
    globals()[p.parse_args().phase]()
