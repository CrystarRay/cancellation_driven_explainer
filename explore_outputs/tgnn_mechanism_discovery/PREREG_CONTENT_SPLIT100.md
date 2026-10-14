# Preregistered Content-Split Batch-100 Extension

冻结时间：2026-10-13，在读取 20-case content-split 结果后、运行其余 80 cases 前。

状态：confirmatory extension within Wikipedia；不构成跨数据集复现或 novelty proof。

## Frozen inputs

- 使用既有 `wikipedia_batch100_selection.json` 的相同 100 targets 和顺序；
- 使用相同 Wikipedia checkpoint、K=10、两层 TGAT、dropout=0；
- crossing outside 为 P−，crossing inside 为 P+；
- 继续使用 mask-after-recent-K、no-backfill deletion；
- 排除 retimed/displaced boundary pair，只分析既有 non-boundary panel；
- 每个 deletion condition 独立重捕获匹配的 P− donor；
- 不更改 target、panel、checkpoint、模型参数或数据。

## Frozen patch variants

1. `neighbor_subtree_representation`：只替换 candidate 顶层 `seq`；
2. `raw_edge_feature`：只替换 candidate 顶层 `seq_e`；
3. `content`：联合替换 candidate 的 `seq` 与 `seq_e`。

不在本 extension 中选择性加入 time、attention、query 或新的 target 子集。

## Primary outcome and gate

Primary outcome 是每个 target 的 dependency-profile normalized-L1 distance absolute reduction：

`D(P−, original P+) - D(P−, patched P+)`。

Primary hypothesis 针对 `neighbor_subtree_representation`，continuation gate 同时要求：

- target-level median bootstrap 95% CI lower bound > 0；
- positive-reduction target proportion >= 0.60；
- target-level median absolute reduction >= 0.02。

`raw_edge_feature` 与联合 `content` 是预指定 secondary readouts。Edge 若区间跨 0，不解释为“edge
永远不重要”，只解释为当前 probe 顶层 raw-edge-only patch 没有稳定总体中介作用。

## Decision rule

- Primary gate 通过：继续 candidate subtree / root-spine representation tracing，并进入第二数据集复现；
- Primary gate 未通过：把 20-case 结果视为小样本不稳定现象，停止扩大机制主张；
- 不根据 Batch-100 结果回改阈值或选择案例。

## Evidence boundary

该 extension 与 Batch-20 使用相同数据集、模型和最初 20 cases，因此不是独立 replication；它只用于
检验 prevalence 与 target-level uncertainty。真正的普遍性判断仍需要第二数据集或第二 checkpoint。
