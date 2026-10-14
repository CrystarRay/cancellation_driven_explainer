# Candidate-Subtree Batch-100 Extension

日期：2026-10-13。状态：Wikipedia 内预注册扩展；不是独立数据集复现。

## Setup

在查看前 20 cases 的内部 patch 后、运行其余 80 cases 前，冻结了
`PREREG_SUBTREE100.md`。实验继续使用相同 100 targets、checkpoint、K=10、non-boundary panel 和
fixed-window no-backfill deletion。每个 deletion condition 独立捕获 P− lower-subtree donor。

Wikipedia node features 全零，因此不重复 raw-node patch。运行 lower edge、time、edge+time、
edge+time+mask，并保留 full-subtree reconstruction control。

## Preregistered primary gate

Primary variant：`lower_edge_and_time`。

| Criterion | Threshold | Observed | Pass |
|---|---:|---:|---:|
| Median absolute distance reduction | >= 0.015 | 0.0436 | Yes |
| Bootstrap 95% CI lower bound | > 0 | 0.0262 | Yes |
| Positive target proportion | >= 0.60 | 75/100 | Yes |

Primary continuation gate 通过。

## Full results

| Lower-layer patch | Absolute reduction median | Bootstrap 95% CI | Positive targets | Recovery median |
|---|---:|---:|---:|---:|
| Historical edge features only | 0.0234 | [0.0130, 0.0404] | 71/100 | 19.0% |
| Time encodings only | -0.0010 | [-0.0054, 0.0039] | 46/100 | -0.9% |
| Edge + time | 0.0436 | [0.0262, 0.0614] | 75/100 | 32.2% |
| Edge + time + mask | 0.0660 | [0.0459, 0.0764] | 88/100 | 44.7% |
| Full subtree inputs | 0.0660 | [0.0459, 0.0760] | 88/100 | 44.7% |

Edge+time+mask 与 full-subtree deletion profiles 的全 100-case 最大误差为 0。Full subtree 又与上一阶段
top-level neighbor/subtree representation patch 逐案例、逐 deletion 精确一致。因此三层定位链闭合：

`top representation patch → lower full inputs → lower edge/time/mask packet`。

## Transparent post-preregister slices

- Prediction change <= 0.1：32 targets；edge+time median 0.0436，24/32 正向；完整 packet median
  0.0659，27/32 正向。
- Source-root：36 targets；edge+time median 0.0424，28/36 正向。
- Destination-root：64 targets；edge+time median 0.0459，47/64 正向。

Signal 不要求预测发生大幅改变，也同时出现在两个 root sides。

## Mechanism interpretation

目前最具体、仍符合证据边界的行为假设是：

> Top-k admission 不只是向上层加入 candidate 事件。Candidate 在自身时刻会先将过去交互的 edge-feature
> content、相对时间和有效历史位置聚合成 subtree state；这个 state 进入 root aggregation 后，改变其他
> 历史事件的条件作用。

100-case 扩展支持 lower historical edge-feature content 是稳定中介通道。Time encoding 单独移植没有总体
恢复，但 edge+time 联合效果强于 edge-only。当前不能据此声称 factorial interaction，因为 donor/recipient
history components 相关，且 normalized-L1 不是线性 outcome。Mask 的加入完成 reconstruction，但不能把
mask 单独称为根因；它同时表示有效历史位置，并在 deletion conditions 中与 padding 结构共同变化。

## Decision

内部定位成功扩大，不回退到较弱假设。下一步不再继续增加真实数据 hybrid component patches，而是：

1. 构造固定 lower-history 长度与 timestamps 的 edge-content control；
2. 构造固定 edge content 与长度的 time-order control；
3. 在 Reddit TGAT 上先复现完整 subtree mediation，再测试相同内部分解。

只有受控实验才能进一步判断 edge/time 是否存在真正交互，以及 history-count/mask 是机制还是当前删除
语义的一部分。

机器可读结果：`results/wikipedia_subtree100.json`。
