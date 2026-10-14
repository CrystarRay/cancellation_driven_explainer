# Mechanism Localization: Path, Backfill, and Conditional Interaction

日期：2026-10-13。状态：post-hoc candidate mechanism diagnostics。

## Question

Batch-100 发现 root Top-k crossing 会改变未被直接交换事件的 intervention response。本分析区分：

1. baseline structural sampler path 是否改变；
2. deletion-with-backfill 是否制造或放大变化；
3. 在 baseline path 不变、且禁止 backfill 时，conditional effect 是否仍改变。

## Baseline path localization

对每个 non-boundary panel event，比较 crossing 两侧完整 occurrence multiset：root side、depth、
ancestor event path、query node、slot、neighbor 和 event ID；连续 timestamp 不进入 structural key。

| Result | Value |
|---|---:|
| Targets with structurally unchanged panel events | 100/100 |
| Targets with structurally changed panel events | 58/100 |
| Unchanged-group target mean excess median | 0.0780 |
| Changed-group target mean excess median | 0.0443 |
| `changed − unchanged` median | -0.0215 |

因此 non-boundary signal 并不集中在 baseline sampled path 改变的事件。不过真实删除会 backfill，
baseline-stable event 的删除 footprint 仍可能因 crossing 而改变，不能直接解释为 attention reweighting。

## Fixed-window no-backfill diagnostic

在冻结 manifest 的前 20 个 SHA256-selected cases 上，增加 mask-after-recent-K 删除：先选定相同
Top-k window，再 mask event，不允许更旧事件回填。该读数不是 chronological history removal，
只用于隔离 deletion-induced resampling。

| Metric | Fixed-window result |
|---|---:|
| Full panel excess median | 0.1588 |
| Non-boundary excess median | 0.1132 |
| Non-boundary excess positive | 20/20 |
| Structurally unchanged events mean excess median | 0.0200 |
| Structurally unchanged positive | 20/20 |
| Structurally changed events mean excess median | 0.0231（11 targets） |
| `changed − unchanged` median | -0.0007（11 targets） |

同一 20 cases 的 backfill non-boundary excess median 为 0.2049。因此 backfill 明显放大变化，但
fixed-window 仍保留约一半量级的 non-boundary signal。

## Current mechanism interpretation

目前最稳妥的候选机制是：

> Top-k boundary crossing 不仅替换一个历史事件，还会改变其他、结构路径保持不变的历史事件在
> 当前 context 中的条件作用；真实历史删除触发的 backfill interaction 会进一步放大这种变化。

这比“多跳中更多事件被重新采样”更符合当前数据。它仍不能区分：

- attention/context interaction；
- time-encoding interaction；
- neighbor/node-feature 与 edge-feature 内容差异；
- TGAT 非线性聚合产生的一般 interaction。

因此暂不使用 “attention redistribution mechanism” 作为结论。下一步应对 candidate/displaced pair
进行 feature-content、neighbor identity 和 time-lag 的受控分解。

## Evidence boundaries

- localization 是 Batch-100 后提出的 post-hoc 分析；
- fixed-window 只有 20 个 hash-selected cases；
- 20-event panel median 只覆盖 trace-union 的约 23%，偏向高 multiplicity events；
- event-level rows 不是独立样本，所有汇总保持 target level；
- fixed-window masking 与真实历史删除回答不同问题，不能替代 primary backfill intervention。

