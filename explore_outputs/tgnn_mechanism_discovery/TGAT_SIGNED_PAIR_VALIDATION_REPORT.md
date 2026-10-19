# 有符号成对交互解释器：独立目标验证

2026-10-17。沿用[先导实验](TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md)中冻结的 TGAT 解释器、六事件候选池、真实单事件相加对照和三项判据，在先导实验未见的公开目标上验证。**限定结论：** 在满足六事件输入条件的 Wikipedia 59 个和 Reddit 60 个剩余目标上，候选方法再次降低成对删除预测误差，并提高所选反事实删除对的实际目标概率增益；事实解释的双数据集判据仍未通过。没有重新训练模型或在留出目标上调参。

## 覆盖与实验边界

原定“剩余 60/60 个目标全部评估”的[协议](PREREG_TGAT_SIGNED_PAIR_VALIDATION.md)在读取输入阶段失败：Wikipedia 目标事件 `17069` 的一跳历史不足六个不同事件。该失败发生在任何解释选择或成对结果产生之前，保留[原始失败记录](runs/tgat_signed_pair_validation/FEASIBILITY_FAILURE.md)，不能算原协议通过。新的[预先锁定的可评估目标协议](PREREG_TGAT_SIGNED_PAIR_ELIGIBLE_VALIDATION.md)按相同输入规则纳入 Wikipedia 59/60、Reddit 60/60，不补位、不查看模型结果筛选。覆盖门槛事先设为每数据集至少 57/60，两个数据集均达到；结论只适用于这种可评估目标。

先导实验的40个目标和本轮剩余目标按既定 SHA-256 顺序互斥。使用原先字节不变的解释与评估实现：先冻结输入、代码、模型与目标；两个数据集各自计算解释及选对，**同时封存选择文件后**才运行全部真实成对删除。每个查询有15个候选对。相加对照和候选方法共享原生基线及六次真实单事件删除；候选另计算第一层局部响应和顶层交互修正。所有效应指冻结模型在固定采样及无补位删除口径下的预测变化。

## 预定判据与结果

增量定义为候选相对相加对照的改善；95%区间按**查询**作10,000次固定种子 bootstrap，同一查询的15对不是独立样本。每项要求两数据集的均值和区间下界都大于零。

| 指标 | Wikipedia，n=59：均值 [95%区间] | Reddit，n=60：均值 [95%区间] | 双数据集判据 |
|---|---:|---:|---|
| 成对 logit MAE 改善 | +0.07591 [+0.05566,+0.09967] | +0.06570 [+0.05252,+0.07994] | **PASS** |
| 事实解释概率误差改善 | +0.000391 [−0.000028,+0.001000] | +0.000862 [+0.000297,+0.001570] | **FAIL** |
| 反事实目标概率增益改善 | +0.03418 [+0.00610,+0.07504] | +0.00439 [+0.00151,+0.00816] | **PASS** |

| 数据集 | 相加→候选成对 logit MAE↓ | 相加→候选事实概率误差↓ | 相加→候选反事实目标概率增益↑ | 反事实翻转率，相加→候选 |
|---|---:|---:|---:|---:|
| Wikipedia | 0.11887→0.04296 | 0.001230→0.000840 | 0.06473→0.09891 | 3.39%→6.78% |
| Reddit | 0.08954→0.02384 | 0.003734→0.002872 | 0.12538→0.12978 | 20.0%→20.0% |

事实任务在两个数据集的点估计都改善，但 Wikipedia 的区间跨零，因此不能称该任务已经验证。反事实选择的很多查询没有增益差异：Wikipedia 28/59、Reddit 50/60 的实际增益与相加法相同。Wikipedia 最大单例改善约 +0.899，去掉该例后的平均增量从 +0.03418 降为 +0.01926；这是事后敏感性描述，不能替换预定判据。Reddit 反事实翻转率没有提升，不能据概率增益声称跨数据集翻转率改善。

先导实验和本轮验证各自独立判定，**没有合并数据来挽救失败指标**。两轮都支持固定六候选事件对上的反事实局部解释改进；均未通过事实任务的双数据集判据。

## 审计与适用范围

独立审计通过：119个查询、1,785个原生成对结果、60次新鲜成对模型重放、476次选对校验；最大重放误差为0。所有原生结果的生成时间均晚于双数据集选择封存。解释时间中位数 Wikipedia 0.108秒、Reddit 0.108秒，仅为该CPU环境下候选方法的描述值；相加法未独立计时，不声称速度优势。

该方法目前依赖发布的 TGAT 权重和第一层/顶层结构，只测试了公开正目标、最近一跳六事件池及成对删除。现有结果尚不支持任意长度解释子图、一般 TGNN、TGN 或真实世界因果解释。没有在统一候选池、删除语义和评价预算下运行 QIEA-TGX、TempME 或其他强基线，不能声称胜过已发表的解释器。

- [锁定的验证协议](PREREG_TGAT_SIGNED_PAIR_ELIGIBLE_VALIDATION.md)、[目标/源码/资产锁](runs/tgat_signed_pair_eligible_validation/lock.json)、[选择封存](runs/tgat_signed_pair_eligible_validation/selections_manifest.json)
- [逐查询完整分析](runs/tgat_signed_pair_eligible_validation/analysis.json)、[独立审计](runs/tgat_signed_pair_eligible_validation/audit.json)、[运行清单](runs/tgat_signed_pair_eligible_validation/run_summary.json)
- [Wikipedia选择](runs/tgat_signed_pair_eligible_validation/wikipedia_selections.json)及[成对原生结果](runs/tgat_signed_pair_eligible_validation/wikipedia_outcomes.json)、[Reddit选择](runs/tgat_signed_pair_eligible_validation/reddit_selections.json)及[成对原生结果](runs/tgat_signed_pair_eligible_validation/reddit_outcomes.json)
- [冻结方法实现](runs/tgat_signed_pair_explainer/experiment.py)、[可评估目标入口](runs/tgat_signed_pair_eligible_validation/validation.py)

外部工作：[QIEA-TGX，AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/download/39621/43582)；[TempME，NeurIPS 2023](https://graph-and-geometric-learning.github.io/projects/tempme)。
