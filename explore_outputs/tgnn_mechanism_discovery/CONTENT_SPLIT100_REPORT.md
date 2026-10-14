# Content-Split Batch-100 Report

日期：2026-10-13。状态：Wikipedia 内预注册扩展；不是独立数据集复现。

## Question

20-case root-attention patch 显示，联合替换 candidate 的 neighbor/subtree representation 与 raw edge
feature 可以显著恢复 P− 的历史依赖 profile。本扩展进一步区分：恢复主要来自多跳历史表示，还是静态
edge feature？

预注册规则见 `PREREG_CONTENT_SPLIT100.md`。使用冻结的相同 100 targets、checkpoint、K=10、
non-boundary panel 和 fixed-window no-backfill deletion。每个 deletion condition 都重新捕获匹配 donor。

## Primary result

Primary patch 只替换 candidate 在顶层 root attention 中的 `seq`，即其 lower-layer neighbor/subtree
representation。

| Primary criterion | Frozen threshold | Observed | Pass |
|---|---:|---:|---:|
| Median absolute distance reduction | >= 0.02 | 0.0660 | Yes |
| Bootstrap 95% CI lower bound | > 0 | 0.0470 | Yes |
| Positive target proportion | >= 0.60 | 88/100 | Yes |

Primary continuation gate 通过。完整 bootstrap 95% CI 为 [0.0470, 0.0760]；辅助恢复比例中位数为
44.7%。

## Component comparison

| Patch | Absolute reduction median | Bootstrap 95% CI | Positive targets | Recovery median |
|---|---:|---:|---:|---:|
| Neighbor/subtree representation | 0.0660 | [0.0470, 0.0760] | 88/100 | 44.7% |
| Raw edge feature | 0.0000 | [0.0000, 0.0027] | 45/100 | 0.0% |
| Combined content | 0.0766 | [0.0628, 0.1002] | 94/100 | 59.1% |

Raw-edge-only patch 没有稳定总体中介作用。这不等于 edge features 对 TGAT 永远不重要；它只说明在
当前 Top-k boundary probes 中，把 candidate 顶层 raw edge feature 换回 displaced edge feature，通常
不能把 dependency profile 拉回 P−。

## Robustness slices

- Prediction change <= 0.1：32 targets；representation reduction median 0.0659，27/32 正向；
  combined content median 0.0752，28/32 正向。
- Source-root probes：36 targets；representation median 0.0454，29/36 正向。
- Destination-root probes：64 targets；representation median 0.0711，59/64 正向。

因此 signal 不依赖预测必须大幅变化，也不只存在于一个 root side。

## Mechanism update

当前证据把 Sampling-Gated Context Recomposition 进一步收紧为：

> 当 candidate 跨入 recent-K window 时，它携带的 lower-layer historical representation，而不是单独的
> raw edge feature 或顶层 root-lag encoding，会稳定改变 root aggregation 中其他事件的条件作用。

这里的 `seq` 已经包含 candidate node 在其事件时刻的一层历史聚合，因此它不是简单 node identity。
当前实验尚未分辨 `seq` 内部究竟由 candidate raw node feature、candidate 自身历史邻域、其时间编码，
还是其 lower-layer attention 结构驱动。

## Decision

该方向值得继续，且优先级如下：

1. 对 candidate subtree 的 lower-layer representation 做内部组件 patch，定位 `seq` 的形成机制；
2. 使用已找到的 Reddit TGAT checkpoint 和 processed data 做独立数据集复现；
3. 第二数据集通过后，再决定是否发展完整理论、synthetic generator 和正式命名。

不优先继续研究 raw-edge-only 路径，也不把当前结果描述成跨数据集普遍规律。

机器可读结果：`results/wikipedia_content_split100.json`。
