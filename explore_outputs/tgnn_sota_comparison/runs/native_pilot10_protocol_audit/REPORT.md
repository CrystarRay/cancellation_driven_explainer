# 对比结论撤回与协议审计

**撤回此前“已 beat 原版/SOTA”的结论。先前数字可复算，但该胜出解读不受当前实验支持。**

本次未调整解释器、未重新选事件、未换样本或模型。对相同三方法、十目标，调用原生评测器重新前向计算清零与均值替换两种模式，共3120个预算点。

## 已确认的问题

1. TGNNSHAP论文的概率fidelity定义为保留解释后的负绝对预测误差：`-abs(p_full-p_retained)`，越接近0越好。论文主表还对整条稀疏度曲线取AUC。此前选用的删除后绝对logit变化，以及随后重评的clipped probability drop，都不是这个主指标。
2. 冻结Ours选择目标是最大化删除后的绝对logit变化；宿主QIEA接口传入`factual=True, existed=True`，最大化保留子图的链接概率。没有运行QIEA的counterfactual分支，却将其删除分数解读为“原版水平”，结论不成立。
3. SHAP解释时使用均值替换；旧评测使用清零。两种方式都在其论文中出现，不能仅凭这一差异断言实现错误。本次对全部方法同时复算两种方式，不挑选有利结果。
4. 共用17.2%预算上限并非实际删除相同个数：Ours/SHAP平均选择23.2条，QIEA平均13.2条。原截图使用的固定k、模型、目标和协议也没有得到复现。

## 相同十目标的重新前向结果

保留误差 = `100*mean(abs(p_full-p_retained))`，单位为概率百分点，越低越好；这是便于阅读的误差表达，其负值对应论文fidelity。

| 方法 | 清零：保留误差 ↓ | 均值替换：保留误差 ↓ | 清零：保留fidelity曲线AUC ↑ | 均值替换：AUC ↑ |
|---|---:|---:|---:|---:|
| Ours | 10.0397 | 7.1441 | -0.091144 | -0.068888 |
| TGNNSHAP | 3.0711 | 1.8421 | -0.025240 | -0.019754 |
| QIEA-TGX（宿主移植版） | 9.9442 | 13.6682 | -0.110654 | -0.146839 |

**TGNNSHAP在这项保留式指标上优于Ours，两个扰动模式及曲线AUC均如此。**

这仍是10目标的诊断，不是完整复现论文表。删除式分数与保留式分数衡量不同性质，不能互换为同一“fidelity胜出”结论。当前也不能据此断言该机制无效或基线有错。

## 可追溯性与边界

- 冻结checkpoint、目标文件与解释文件哈希均核对；原始输出完整保留。
- TGNNSHAP固定commit的tracked Python/YAML无差异；SHAP API桥接仍单独记录。源代码未改不等于比较设计公平。
- 目标清单由预先固定的`random.seed(42)`从实际时间测试集生成；本次未进行按结果筛样本。
- 原审计PASS只证明数值重放和文件一致性，不能证明协议对齐或基线充分复现。
- 后续先确定保留式或反事实删除式任务，验证对应原生分支和完整数据/预算/掩码契约，再冻结同一10目标比较。不能在看到结果后换有利指标宣布胜出。

## 来源

- [TGNNSHAP论文§6.1–6.2](https://arxiv.org/html/2604.24078#S6.SS1)
- `sources/TGNNSHAP/Explainers/External/QIEATGX/Explainer.py:147–159`：factual参数及最大概率选择。
- `runs/ours_native_v1_locked/ours.py:165`：删除后绝对logit变化目标。
- `sources/TGNNSHAP/Evaluation/explain_and_evaluate.py:386–388`：先前选用的logit列。
- `summary.json`：本次结果、原始解释哈希、固定权重哈希及全部逐目标分数。
- `native_framework/audit_protocol_mismatch.py`：本次重新前向计算脚本。
