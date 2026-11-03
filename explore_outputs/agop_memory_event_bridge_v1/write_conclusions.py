"""Add interpretation and the explicitly post-hoc numerical diagnostic."""
from bridge import HERE, read

result = read(HERE / 'RESULTS.json')
follow = read(HERE / 'NUMERICAL_FOLLOWUP.json')
summary = '''## 结果解释

原型在本次条件面板上有可行性信号：保留4/8时，AGOP rank-8平均概率差0.001478、KL 0.00003439，低于recency和随机的平均误差。与mean-gradient joint相比仅2个查询更好、18个预测误差打平；主预算选择集合17/20相同。按5个anchor分组的描述性区间触及0，因此尚未证明稳定的完整几何增益。Full和rank-8在主预算20/20查询中选择相同。

同时保留以下限制：

- 与mean absolute event response的均值差主要来自一个查询，另一个查询略差；不能把均值优势解释为普遍逐查询优势。
- 使用组合的实际状态差替代单事件变化相加时，主预算分数与真实效应的相关性从0.556提高到0.874，但主预算所选集合的概率差几乎不变。保留2/8时，该昂贵诊断的概率差从0.03234降至0.01350。它提示联合状态/读取变化的加法近似存在限制，不能单独归因于memory叠加，也不是已经得到的高效新算法。
- 当前梯度方法共享真实单事件memory重放和读取情境探测；构造成本包含这些查询。与便宜的recency相比不能宣称计算更省。
- 后续优先验证可扩展的联合影响近似和独立案例；在此之前不把本pilot当作已优于MemExplainer的解释器。

'''
report = (HERE / 'REPORT.md').read_text()
report = report.replace('## 主结果：保留4/8个事件', summary + '## 主结果：保留4/8个事件', 1)
appendix = ['\n## 数值失败后的诊断（不替换主结果）\n',
    '主查询预定差分检查为56/60通过，失败集中在4086_8741和41_8626。保留全部20个查询作为主结果，所有选择和评价不变。缩小步长至3e-5时，两个梯度方向的数值导数分别为2.0973/3.6446，接近梯度预测2.0944/3.6437；这与较窄局部线性范围一致，但原定步长下仍判为未通过，不能通过事后换步长消除失败。\n',
    '下面仅给出通过预定检查的18个查询的事后敏感性分析；它不是新主结果，也不是独立验证集。\n',
    '| 方法 | 概率差 | KL |', '|---|---:|---:|']
for row in follow['qualified_query_sensitivity_table']:
    if row['retained'] == 4 and row['method'] in ('agop_rank8', 'mean_joint', 'mean_abs_event', 'single_joint', 'recency', 'random'):
        appendix.append(f"| {row['method']} | {row['probability_difference']:.6f} | {row['kl']:.8f} |")
appendix += ['\n完整步长扫描与全预算18查询表见NUMERICAL_FOLLOWUP.json。报告进度中曾误称主查询全部差分通过，最终汇总与本表明确纠正为56/60。',
             '\n图：[结果图](results.png) · [PDF](results.pdf)。独立SVD重算5120个代理分数，最大误差1.07e-14；旧尝试前四个案例的原始梯度、memory差和预测值完全一致。']
(HERE / 'REPORT.md').write_text(report + '\n'.join(appendix) + '\n')
with (HERE / 'SCIENTIFIC_CHANGELOG.md').open('a') as f:
    f.write('\nFinal checks: 56/60 main finite differences passed under unchanged thresholds; two query failures remain in the primary 20-query analysis. A post-hoc step sweep and an 18-query sensitivity table were added without changing selectors or primary results. An unused, shadowed run-module import in the follow-up script failed before any computation and was removed; its error log is retained. Direct SVD agrees with all 5120 rank-8 surrogate scores (max error 1.07e-14).\n')
with (HERE / 'RUN_RECORD.md').open('a') as f:
    f.write('\nAdditional stages: `audit_fit.py`, `numerical_followup.py`, `figures.py`, `write_conclusions.py`, then `finalize.py`. The numerical follow-up is post-hoc and does not change the primary comparison. The final figure shows the stronger shared-probe mean-gradient comparator.\n')
print({'report_written': True, 'primary_queries': 20, 'numerically_qualified_queries': 18})
