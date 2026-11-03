"""Render the audited machine summary without hand-transcribing metrics."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
s=json.loads((HERE/'SUMMARY.json').read_text())
rows={r['setting']:r for r in s['settings']}
w=rows['wikipedia_tgat']; r=rows['reddit_tgat']
labels={'gradient':'单次梯度','mean_gradient':'平均梯度的绝对值','mean_abs_gradient':'平均绝对梯度',
'agop_diagonal':'AGOP 对角分数','agop_rank2':'AGOP rank-2','integrated_gradients':'IG（64 点）',
'attention_sum':'注意力聚合','recent':'最近事件','random':'随机排序（32 次平均）'}
text=['''# AGOP 事件重要性：四个设置的验证结果

本轮结果支持 **AGOP 含有事件敏感性信号**，但不支持“它已经是很强、稳定更优的事件选择器”。
Reddit/TGAT 上有明确的排序提升；新的 Wikipedia/TGAT 查询上没有稳定超过同计算量的平均绝对梯度。
两个数据集的联合删除实验中，“最近事件”都产生更大的平均输出变化。当前原生 TGN 实现的梯度未通过数值检查，不能据此声称跨模型泛化。

## 1. 覆盖了什么

Wikipedia/Reddit × TGAT/TGN，每个数据集 20 个新查询，两种模型共享查询：共 40 个不同事件、80 个模型—查询组合。
这些查询来自时间顺序最后 15%，在任何新重要性或删除结果之前，仅按邻域结构抽样并锁定。
盘点了 421 个计划/选择/目标/manifest 文件，保守排除 5801 个可恢复 ID；该新颖性保证仅限已盘点文件及解析模式。
它不是对所有历史实验都未触碰的证明，也不是多检查点、多次训练或完整 SOTA benchmark。

每个预测 q 有自己的事件坐标向量 a，f_q(a) 是原模型的预测 logit；
用 16 个邻近门值的原生梯度构造 A_q = mean[∇f_q(a)∇f_q(a)^T]。
矩阵属于一个预测的整个候选事件集合，事件的重要性来自其对角坐标等汇总。
本轮主要检验 A_q 的对角分数 mean(g_i²)，不是“每个事件天然拥有一个 AGOP”。
门值缩放原生消息的节点/时间/边输入，零门值不等于结构删除。

主指标是每个查询内部，方法分数与真实单事件结构删除绝对 logit 变化之间的 Spearman，再对查询等权平均。
**0.83 是排序相关性，不是 83% 准确率。** 删除通过原生 preserve-list 接口，在固定原始候选支持集内执行；不把支持集外更早事件重新填入采样槽。
这衡量的是本协议下的删除效应对齐，不是预测正确性、因果识别或反事实解释成功率。

## 2. 数值与实现验证

每个模型—查询组合检查 5 个导数方向：全一门值的最大梯度坐标和一个固定随机方向，以及三个采样种子各自首个上下文的最大坐标。
同时检查全一门值与原生预测一致、完整候选支持集预测一致、独立追踪的重复事件出现次数、邻域恢复及 TGN 状态不变。
所有组合的身份/出现次数检查通过，但导数检查结果不同。

| 设置 | 原始通过方向 | 原始通过查询 | 结论 |
|---|---:|---:|---|
''']
for name in ('wikipedia_tgat','reddit_tgat','wikipedia_tgn','reddit_tgn'):
 row=rows[name]
 status=('通过原协议' if name=='reddit_tgat' else '补充数值分辨率后通过；保留原始失败' if name=='wikipedia_tgat' else '未通过；不报告有效 AGOP 性能')
 text.append(f"| {name} | {row['original_directions_passed']}/100 | {row['original_queries_passed']}/20 | {status} |\n")
text.append('''
Wikipedia/TGAT 查询 157372 的一个上下文方向：autograd=-1.213774，步长 .001/.0001/.00003 的有限差分分别为 -1.032114/-1.142025/-1.215935。
原规则要求两个精细步长都通过，因此原运行确实失败。未观察该设置的删除排名结果前，另立补充协议，
对所有失败设置的每一个失败方向统一追加固定步长 .00002 和 .00001，并保持原容差。
该方向得到 -1.275539 和 -1.239777，均通过；两个 TGN 设置仍失败。
原计划、失败记录和补充运行全部分别保留。Wikipedia 的结果不能写成“原始数值协议全部通过”。

TGN 采用发布检查点中早于查询的固定记忆，不解释记忆形成过程。Wikipedia/Reddit 的最大记忆时间分别为 2218036/2261477.75，均早于本轮所有查询。
问题是当前原生注意力实现的梯度与有限输出变化不符，并非本轮证实了 AGOP 对所有 TGN 都无效。
诊断例 Reddit 查询 605202、事件坐标 605150：autograd=-2.531018，有限差分约 +0.196695。
临时对全遮蔽注意力行重定位后，两者变为 +0.087203/+0.087023，但 logit 也从 6.515614 变成 6.298824。
这把问题定位到原生遮蔽数值路径；它改变了浮点预测，不能充作原模型的成功修复。
所有临时 hook 已移除，原生 logit 完全恢复，源代码和权重未改。

## 3. 所有方法的单事件排序结果

每个上下文方法使用完全相同的 16 个梯度；用三个固定种子分别生成分数和排名后平均指标，不挑选最好种子。
rank-2、IG、注意力和 recency 是预先列出的诊断对照。下表均为同查询、同候选集、同原生删除评估器下的比较。

| 方法 | Wikipedia/TGAT | Reddit/TGAT |
|---|---:|---:|
''')
for name,label in labels.items():
 text.append(f"| {label} | {w['methods'][name]['mean_spearman']:.6f} | {r['methods'][name]['mean_spearman']:.6f} |\n")
text.append('''
AGOP 的 rank-2 分数在两个设置的平均排序相关性都低于对角分数；本轮没有显示非对角矩阵结构带来优势。
因此这些数值更直接地支持“上下文梯度统计有用”，不能单靠它们证明 AGOP 几何具有独特优势。

## 4. 配对提升与不确定性

固定 10000 次查询 bootstrap，种子 20261027。随机种子重复不作为独立查询样本。
同时给出 95% 区间及覆盖全部 8 个原定主对比的保守 family 区间（单个 99.375%，未通过的 TGN 不缩小检验家族）。
这仍是小样本、单检查点的探索证据，不是总体优越性证明。

| 设置 | AGOP 减去 | 平均差 | 95% 区间 | family 区间 | 查询胜/平/负 |
|---|---|---:|---|---|---|
''')
for row in (w,r):
 for method in ('gradient','mean_abs_gradient'):
  d=row['paired_diagonal_minus'][method]
  fmt=lambda v:f'[{v[0]:+.6f}, {v[1]:+.6f}]'
  text.append(f"| {row['setting']} | {labels[method]} | {d['mean']:+.6f} | {fmt(d['ci95'])} | {fmt(d['ci_family8'])} | {d['wins']}/{d['ties']}/{d['losses']} |\n")
text.append('''
Reddit 两个主对比均为正且区间下界为正。新的 Wikipedia 两个主对比都不能排除零，AGOP 相对平均绝对梯度的点估计为负。
之前 fresh20 的 Wikipedia 小幅正收益并未在这批新查询上重复出现，不应通过挑选旧批次或事后合并来宣称稳定胜出。

## 5. 随机采样稳定性

以下是三个上下文种子各自的平均 Spearman，以及种子间事件排名的平均相关性。
后者高并不意味着相对基线的微小提升也稳定。

| 设置 | 方法 | 三个种子各自的均值 | 种子间排名相关性 |
|---|---|---|---:|
''')
for row in (w,r):
 for name in ('mean_abs_gradient','agop_diagonal','agop_rank2'):
  m=row['methods'][name]
  text.append(f"| {row['setting']} | {labels[name]} | {', '.join(f'{v:.6f}' for v in m['seed_mean_spearman'])} | {m['mean_seed_rank_stability']:.6f} |\n")
text.append('''
## 6. 联合事件删除

各查询按同样的实际事件数量，删除最高分的 ceil(10%,25%,50%) 候选事件。
表格是平均绝对 logit 变化，本定义下越大表示对输出扰动越大，不代表语义解释必然越好。
随机对照始终平均 32 次，不是 best-of-32。其余上下文方法平均三个固定种子的曲线。

| 方法 | Wiki 10% | Wiki 25% | Wiki 50% | Reddit 10% | Reddit 25% | Reddit 50% |
|---|---:|---:|---:|---:|---:|---:|
''')
for name,label in labels.items():
 vals=[row['methods'][name]['curves'][str(f)] for row in (w,r) for f in (.1,.25,.5)]
 text.append('| '+label+' | '+' | '.join(f'{v:.6f}' for v in vals)+' |\n')
text.append('''
最近事件在全部六个平均曲线点均最强。单事件敏感性排名与联合删除目标不同；事件相互作用、符号抵消和图重归一化都可能使单事件排名无法直接转化成更好的联合选择。
这六个点支持“当前 AGOP 规则尚未成为更好的联合事件选择器”，不支持泛化的最佳方法宣称。

## 7. 重放、算术、计算成本

两个 TGAT 设置共有 40 个查询完成评分和删除评估；Wikipedia 3290、Reddit 5860 个不同的查询—删除历史被分别重新加载模型逐一重放。
**9150 个重放的最大 logit 误差为 0。** 5760 个排序/实际删除数量检查通过；7200 个记录的均值/删除曲线算术检查通过。
Spearman 另用 SciPy 独立实现核对，原始上下文梯度也重新汇总核对 AGOP 对角、平均绝对梯度和平均梯度分数。
原有 5 个针对门值恒等、重复事件梯度累加、padding、目标盘点和同计算量对照的测试全部通过。
每个锁定的数据/模型/源文件 hash 均复核，评分在删除评估前保存；完整源哈希见各 plan.json。

每个查询评分共 113 次 backward：单次梯度 1，三个独立 16 上下文估计共 48，IG 64。
每个种子下的 AGOP 对角分数单独部署需要 16 次 backward，单梯度只需 1；同计算量的平均绝对梯度也需 16。
不能把 AGOP 相对单梯度的收益说成免费。CPU 组件时间保存在 SUMMARY.json，因存在并发且未做专门性能基准，不作为严格速度结论。
IG 是固定 64 点积分近似，Wikipedia/Reddit 最大完整性残差分别约 0.1223/0.1133；本轮没有验证高精度积分收敛，也不声称击败最优化的 IG 实现。

## 8. 官方方法与尚未完成的范围

已审计本地 TempME/TGNNSHAP 原始实现及之前的可比性记录，未把它们加入成绩表：

- TempME 的已审计源码目录中没有已训练的兼容 explainer 权重，官方流程要求训练并准备 motif 输入；不能用随机权重冒充结果。
- TGNNSHAP 的 Event Explainer 使用 DyGLib 的 TGNN/BatchSubgraphs 和默认值填补，当前 QIEA 原生模型缺少已经验证的同模型连接器。
  旧 DyGLib 主机上的结果具有不同检查点、查询、候选历史和扰动语义，不能搬入本表。填补归因本身可以在共同删除评估器下评价，但必须先完成原生模型接口对齐。
- 没有做官方 SOTA 完整复现，没有训练新模型，也没有通过修改 TGN 注意力实现改变比较对象。缺失方法不算被击败。

本轮可下的结论是：AGOP 是值得继续研究的敏感性统计；Reddit 的对角分数有增益，Wikipedia 的微小增益不稳定，联合事件选择尚无优势。
若继续，最明确的两个问题是：先在单独版本中修复并验证原生 TGN 数值路径；以及研究为何敏感性排名没有转化成联合选择收益。
它们应各自成为新的受控实验，不能把本轮未通过的设置改名成成功。

## 9. 复核入口

![排序相关性与联合删除结果](results.png)

[下载 PDF 图](results.pdf)。

- [SUMMARY.json](SUMMARY.json)：完整指标、区间、各查询分数、种子稳定性和成本。
- [PROTOCOL.md](PROTOCOL.md) / [RESOLUTION_PROTOCOL.md](RESOLUTION_PROTOCOL.md)：原始协议与唯一补充分辨率协议。
- [原始运行](runs/) / [补充运行](runs_resolution_v1/)：全部计划、失败和成功记录。
- [TGN 诊断重放](TGN_MASK_DIAGNOSTIC_REPLAY.json) / [官方接口审计](CONNECTOR_AUDIT.json)。
- [COMPARABILITY_REPORT.md](COMPARABILITY_REPORT.md) / [SCIENTIFIC_CHANGELOG.md](SCIENTIFIC_CHANGELOG.md)。
''')
(HERE/'REPORT.md').write_text(''.join(text))
