"""Render audited candidate results and an exportable scientific figure."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RUN=Path(__file__).resolve().parent
analysis=json.loads((RUN/'analysis.json').read_text())
audit=json.loads((RUN/'audit.json').read_text())
assert audit['status']=='PASS'

fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
for ax,key,title in zip(axes,('pair_mae','factual','counterfactual'),
                        ('Pair logit MAE improvement','Factual probability-error improvement','Counterfactual probability-gain improvement')):
    ax.axhline(0,color='#444444',linewidth=.8)
    for j,ds in enumerate(('wikipedia','reddit')):
        values=analysis['datasets'][ds]['comparisons'][key]
        color=('#1678a8','#c37023')[j]
        ax.scatter(j+np.linspace(-.15,.15,len(values['values'])),values['values'],s=12,alpha=.35,color=color)
        ax.errorbar(j,values['mean'],yerr=[[values['mean']-values['bootstrap_95'][0]],
                                              [values['bootstrap_95'][1]-values['mean']]],
                    fmt='D',capsize=4,color=color,markersize=7)
    ax.set_xticks((0,1),('Wikipedia','Reddit'));ax.set_title(title,fontsize=10)
    ax.set_ylabel('Additive minus CSI' if key!='counterfactual' else 'CSI minus additive')
    ax.grid(axis='y',alpha=.2)
fig.suptitle('Signed interaction pair explainer: fixed40 queries/dataset, six-event pools\nDots are queries; diamonds and whiskers are mean and query-bootstrap 95% intervals')
for ext in ('png','pdf'):fig.savefig(BASE/f'TGAT_SIGNED_PAIR_EXPLAINER.{ext}',dpi=180)
plt.close(fig)

lines=['# 有符号成对交互解释器：TGAT 候选实验', '',
       '2026-10-17。用户将研究目标转向更好的 explainer。本轮实现了一个**有符号成对事件删除解释器候选**，使用已验证的历史路径响应估计两个事件同时删除时的交互。模型没有重新训练。',
       '', '**内部试验结论：** 相对于“六个真实单事件删除效果直接相加”的同预算对照，候选方法在 Wikipedia 与 Reddit 上都更准确地预测了成对删除的 logit，也选出了反事实效果更大的删除对。事实解释的优势只在 Reddit 通过；Wikipedia 未通过。结论限于固定六事件池、每数据集40个查询及本次无补位删除口径。',
       '', '## 方法', '',
       '设 f0 为当前预测logit，fi、fj为单独删除事件i、j后的原生模型logit。对照预测为 fi+fj−f0。候选方法缓存第一层历史状态，估计两个事件删除时的顶层响应；从中提取交互修正 τij，再用 fi+fj−f0+τij 预测成对删除。输出带符号的单事件删除效应 d_i=f0−fi、d_j=f0−fj 和 τij。正负效应可以相互抵消。',
       '', '每个查询的六个候选事件固定为两端点各三个最近可见事件，不足时从两端点最近历史补齐。两方法共享基线、候选集和六次原生单事件查询。候选方法另外运行一层局部删除以及22次较浅的顶层计算。事实任务选删除后最接近原预测的一对；反事实任务选最能压低原预测类别概率的一对。所有选择在1,200个原生成对结果计算之前封存。',
       '', '## 预定判据', '',
       '| 指标：候选相对相加对照的增量 | Wikipedia 均值 [95%区间] | Reddit 均值 [95%区间] | 双数据集判据 |',
       '|---|---:|---:|---|']
for name,label,unit in (('pair_mae','成对logit MAE改善',''),('factual','事实概率误差改善',''),('counterfactual','反事实目标概率增益改善','')):
    cells=[]
    for ds in ('wikipedia','reddit'):
        c=analysis['datasets'][ds]['comparisons'][name]
        cells.append(f'{c["mean"]:+.4f} [{c["bootstrap_95"][0]:+.4f}, {c["bootstrap_95"][1]:+.4f}]')
    lines.append('| '+label+' | '+' | '.join(cells)+' | '+('PASS' if analysis['gates'][name] else 'FAIL')+' |')
lines += ['', '区间以查询为单位进行10,000次固定随机种子自助抽样；每个查询的15个事件对不当作15个独立样本。三个判据分别保留，不能用反事实通过挽救事实失败。',
          '', '事后稳健性描述（不改变判据）：成对logit MAE在两个数据集各40/40个查询上都改善。反事实事件对与相加对照相同的查询分别有23/40（Wikipedia）和25/40（Reddit）；不同的查询中，候选分别在16/17和13/15个查询上改善。Wikipedia的最大单例改善占均值增量约一半；去掉它后，40查询均值增量从+0.0450变为+0.0225。这个事后检查提醒不要把通过门槛误读成每个查询都会有明显收益。',
          '', '## 实际解释质量与成本', '',
          '| 数据集 | 方法 | 事实概率误差↓ | 反事实目标概率增益↑ | 反事实翻转率↑ |',
          '|---|---|---:|---:|---:|']
for ds in ('wikipedia','reddit'):
    d=analysis['datasets'][ds]
    for method,label in (('additive','真实单事件相加'),('csi','有符号交互候选'),('recency','最近事件'),('oracle','离线15对原生上界')):
        v=d['methods'][method]
        lines.append(f'| {ds} | {label} | {v["factual_probability_error"]:.4f} | '
                     f'{v["counterfactual_probability_gain"]:.4f} | {100*v["counterfactual_flip"]:.1f}% |')
lines += ['', 'Wikipedia 的事实误差0.0019→0.0024，候选方法略差；Reddit为0.0059→0.0035。反事实目标概率增益 Wikipedia 0.1570→0.2020，Reddit 0.1144→0.1252。预测翻转率 Wikipedia 15%→17.5%，Reddit两方法均7.5%，因此本轮不能声称两数据集的翻转率改善。离线oracle读取全部15对结果，只是可达上界，不属于同查询预算的方法。',
          '', '| 数据集 | 相加成对logit MAE | 候选MAE | 相反且近似抵消的单事件对占比 | 候选解释时间中位数 | 15对原生评测时间中位数 |',
          '|---|---:|---:|---:|---:|---:|']
for ds in ('wikipedia','reddit'):
    d=analysis['datasets'][ds];rows=d['rows']
    add=np.mean([r['pair_mae']['additive'] for r in rows]);csi=np.mean([r['pair_mae']['csi'] for r in rows])
    lines.append(f'| {ds} | {add:.4f} | {csi:.4f} | {100*d["opposed_canceling_pair_rate"]:.1f}% | '
                 f'{d["median_explain_seconds"]:.3f}s | {d["median_native_pair_oracle_seconds"]:.3f}s |')
lines += ['', '时间是该CPU环境中的描述值；候选解释时间含基线、一层局部响应、六次原生单事件查询与全部顶层组合；“15对原生评测时间”仅含成对原生评测，不是可直接比较的完整解释器运行时间。相加法的独立耗时未单独计量，因此不宣称速度胜出。',
          '', '## 两个预先固定的首例', '',
          '| 数据集 / 目标事件 | 候选选中的反事实删除对 | 单事件删除效应 d_i / d_j | 交互 τ | 预测成对logit / 真实成对logit |',
          '|---|---|---:|---:|---:|']
for ds in ('wikipedia','reddit'):
    select=json.loads((RUN/f'{ds}_selections.json').read_text())['cases'][0]
    outcome=json.loads((RUN/f'{ds}_outcomes.json').read_text())['cases'][0]
    pair=select['selected']['csi']['counterfactual'];key=','.join(map(str,pair));f0=select['baseline_logit']
    d=[f0-select['singleton_logits'][str(k)] for k in pair]
    lines.append(f'| {ds} / {select["target_event_id"]} | {key} | {d[0]:+.4f} / {d[1]:+.4f} | '
                 f'{select["interaction_tau"][key]:+.4f} | {select["csi_predictions"][key]:+.4f} / {outcome["native_pair_logits"][key]:+.4f} |')
lines += ['', '这些示例按封存的目标顺序取首例，未按结果挑选。返回的交互是**模型内部这一固定采样语义下的解释量**，不自动对应现实世界移除事件后的社会因果效应。',
          '', '## 可比性与局限', '',
          '- QIEA-TGX 的公开目标列表和原始TGAT资产用于本轮。其论文使用更多候选历史事件、不同的子图保留/删除口径和不同的完整评测，我们没有运行同口径QIEA/TempME/T-GNNExplainer对照，因此不能宣称超过这些方法或达到SOTA。',
          '- 方法依赖TGAT第一层及顶层结构，当前还没有TGN或其他架构验证。所有查询都是已有公开基准的正目标，固定六事件池偏向一跳最近事件，不能代表一般两跳解释。',
          '- 候选修正假设单个历史事件的一层局部删除响应可以叠加；交叠删除会破坏这一假设，故有残留预测误差。评测关注成对删除；大解释子图的质量与可读性尚未验证。',
          '- 每数据集40个目标、三个预定指标与查询自助抽样属于探索性内部试验；用户目标是更好的explainer，但需要扩大目标/事件预算、同口径强基线和架构复现后才能作更广的主张。',
          '', '## 完整性', '',
          f'- {audit["counts"]["queries"]}查询、{audit["counts"]["pairs"]}成对原生结果、{audit["counts"]["fresh_pair_replays"]}固定首例新鲜重放、{audit["counts"]["selection_checks"]}选择校验全部审计通过；最大新鲜重放误差{audit["max_fresh_error"]:.3g}。',
          '- 所有80个目标与六事件候选集在结果前锁定；两份解释选择文件在原生成对结果之前封存。原始TGAT/数据/旧机制结果保持原样。',
          '', '- [预定实验协议](PREREG_TGAT_SIGNED_PAIR_EXPLAINER.md)、[目标与源码锁](runs/tgat_signed_pair_explainer/lock.json)、[选择封存记录](runs/tgat_signed_pair_explainer/selections_manifest.json)',
          '- [方法源码](runs/tgat_signed_pair_explainer/experiment.py)、[完整分析](runs/tgat_signed_pair_explainer/analysis.json)、[独立审计](runs/tgat_signed_pair_explainer/audit.json)',
          '- [Wikipedia选择](runs/tgat_signed_pair_explainer/wikipedia_selections.json)与[原生成对结果](runs/tgat_signed_pair_explainer/wikipedia_outcomes.json)、[Reddit选择](runs/tgat_signed_pair_explainer/reddit_selections.json)与[原生成对结果](runs/tgat_signed_pair_explainer/reddit_outcomes.json)、[运行清单](runs/tgat_signed_pair_explainer/run_summary.json)',
          '- [PNG结果图](TGAT_SIGNED_PAIR_EXPLAINER.png)、[PDF结果图](TGAT_SIGNED_PAIR_EXPLAINER.pdf)',
          '', '先前研究机制：[训练因素拆分](TGAT_TRAINING_FACTORS_REPORT.md)。外部相关方法：[QIEA-TGX，AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/download/39621/43582)；[TempME，NeurIPS 2023](https://graph-and-geometric-learning.github.io/projects/tempme)。', '']
(BASE/'TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md').write_text('\n'.join(lines))
print('Audited report and standalone PNG/PDF written')
