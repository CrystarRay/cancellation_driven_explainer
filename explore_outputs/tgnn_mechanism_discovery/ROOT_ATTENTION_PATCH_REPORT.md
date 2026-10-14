# Root-Attention Component Patching

日期：2026-10-13。状态：post-hoc candidate mechanism diagnostic，前 20 个冻结案例。

## Question

此前的 fixed-window 诊断确认：一个事件跨过 recent-K 边界后，未被直接交换的历史事件也会改变
删除效应。这里进一步问：这种依赖重组由进入窗口的事件的哪种信息驱动？

对 crossing outside 条件记作 P−，crossing inside 条件记作 P+。在 P+ 的 probe root 顶层
attention 中，将 candidate 槽位的组件换成 P− displaced 槽位的对应组件：

- `content`：neighbor/subtree representation 加 raw edge feature；
- `root_lag_time`：root cutoff 到 candidate event 的时间差编码；
- `root_query`：root 经 lower-layer 历史聚合形成的 query state；
- `attention_weights`：保留 P+ 的 value，只把 P− 每个 head 的权重按 event ID 对齐后移植，
  并重新计算 attention aggregation output；
- `candidate_content_time_and_root_query`：candidate content、time 与 root query 联合替换，
  不包含 attention-weight patch。

每删除一个 non-boundary panel event，都会在相同 fixed-window mask 条件下重新捕获 P− donor，
再 patch 对应 P+。因此 donor 与 recipient 的 mask、slot 和 subtree 条件匹配。主读数是 P− 与
patched P+ 删除效应向量之间 normalized-L1 距离的绝对减少；恢复比例只作为辅助量。

## Integrity gates

- recorder-only logit 与普通 frozen inference 误差：20/20 为 0；
- self-patch logit 误差：20/20 为 0；
- 每次 `get_prob` 顶层 hook 恰好两次，只 patch probe 指定的 source 或 destination root 一次；
- P−/P+ root window 必须严格满足 displaced → candidate 的单事件替换；否则 hard fail；
- 未修改 vendored TGAT 或 checkpoint。

## Results

原始 P−/P+ fixed-window non-boundary dependency distance 中位数为 0.1427。结果如下：

| Patch | 距离绝对减少中位数 | Bootstrap 95% CI | 正向案例 | 恢复比例中位数 |
|---|---:|---:|---:|---:|
| Candidate content | 0.0544 | [0.0291, 0.1060] | 19/20 | 46.6% |
| Candidate root-lag time | 0.0005 | [-0.0004, 0.0016] | 12/20 | 0.3% |
| Candidate content + time | 0.0540 | [0.0283, 0.1086] | 19/20 | 46.4% |
| Root query | 0.0106 | [0.0018, 0.0321] | 16/20 | 11.9% |
| Attention weights only | -0.0002 | [-0.0053, 0.0086] | 10/20 | -0.1% |
| Candidate content + time + root query | 0.1253 | [0.0561, 0.1643] | 20/20 | 92.6% |

在 prediction change 不超过 0.1 的 9 个案例中，candidate content 对距离的绝对减少中位数仍为
0.0587，8/9 为正；联合 patch 为 0.1085，9/9 为正。因此该组件机制并不只存在于预测大幅跳变案例。

## Mechanism interpretation

当前证据支持的行为描述是：

> 在已经发生 membership swap 的这些案例中，candidate 的 neighbor/subtree 内容表示与 root 已有的
> lower-layer historical state 都能中介一部分依赖重组；candidate 与 displaced 之间的顶层
> root-lag encoding 差异几乎不能单独解释恢复。

这比“sampling 换了一个事件”更接近机制，因为 patch 改的是模型内部的信息通道，并观察到删除效应
profile 被因果地拉回 P−。Attention-only patch 已经用 donor weights 重新计算 aggregation，而不是只改
记录下来的解释分数；其无总体恢复说明“P− 顶层 root attention weights 的单独移植”不足以恢复 P−
依赖模式。该 hybrid negative intervention 不能排除 attention competition，也不能单独证明机制就是
representation/value 与 query 的组合。

## What is not yet established

- 这是 top-layer、单个 probe root 的 direct-path mediation，不覆盖 candidate 在其他 root 或更深递归
  receptive field 中的所有传播路径。
- `content` 同时包含 subtree representation 和 edge feature，尚未分开两者贡献。
- 当前没有 factorial interaction test，不能从各 patch 的 normalized-L1 中位数是否相加推断
  content-query 非线性交互。
- Attention patch 只覆盖 probe root 的顶层 attention，不代表所有递归层的 attention 都无作用。
- Root-lag patch 没有干预触发 Top-k membership 的离散 recency gate，也没有替换 subtree 内部时间条件。
- 20 cases 来自 Wikipedia 单数据集，属于 Batch-100 后提出的 post-hoc 机制诊断。
- fixed-window masking 不是 chronological removal，也不是 TGN memory replay。

## Decision

该现象值得继续研究，但建议暂时命名为 **Sampling-Gated Context Recomposition**，而不是笼统的
Sampling Cliff 或 Explanation Failure。下一步优先顺序：

1. 将 content 拆成 subtree representation、raw node/edge information；
2. 实现 root-spine context，覆盖 lower-layer root path；
3. 冻结分析规则后扩到 Batch-100，并用第二数据集复现。

完整机器可读结果：`results/wikipedia_component_patch20.json`。
