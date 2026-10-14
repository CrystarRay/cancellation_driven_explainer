# Preregistered Candidate-Subtree Batch-100 Extension

冻结时间：2026-10-13，在读取前 20 cases 的内部 patch 结果后、运行其余 80 cases 前。

状态：Wikipedia 内 confirmatory extension。前 20 cases 已被用于选择该方向，因此不是独立 replication。

## Frozen inputs and semantics

- 使用既有 SHA256 manifest 的相同 100 targets 与顺序；
- 使用相同 Wikipedia checkpoint、两层 TGAT、K=10 和 fixed-window no-backfill deletion；
- 继续排除 retimed/displaced boundary pair；
- 每个 deletion condition 重新捕获匹配的 P− lower-subtree donor；
- component transplant 按 recent-K rank 对齐，是 hybrid diagnostic，不解释为自然历史 replay；
- 不改变 checkpoint、模型参数、target、panel 或 metric。

## Frozen variants

1. `lower_edge_features`；
2. `lower_time_encodings`；
3. `lower_edge_and_time`；
4. `lower_edge_time_and_mask`；
5. `full_subtree_inputs` reconstruction control。

Raw-node 不重复运行，因为 Wikipedia node feature matrix 已验证为全零；完整 history bundle 不重复运行，
因为在全零 node features 下，edge+time+mask 必须与 full subtree control 等价，并由 hard gate 验证。

## Primary outcome and continuation gate

Primary variant 为 `lower_edge_and_time`。Outcome 是 target-level dependency-profile normalized-L1
distance absolute reduction：`D(P−, original P+) - D(P−, patched P+)`。

Continuation gate 同时要求：

- median bootstrap 95% CI lower bound > 0；
- positive target proportion >= 0.60；
- median absolute reduction >= 0.015。

## Secondary outcomes

- edge-only 与 time-only 的 target-level distributions；
- edge+time+mask 与 full subtree control 的 profile equivalence error；
- full subtree control 与已完成 top-level representation patch 的 exact reconstruction gates。

单独组件若 gate 未通过，则回退到“完整 historical packet 有效”，不保留单组件主张。即使 primary gate
通过，也不从 component medians 推断 factorial interaction。

## Decision

- Primary gate 通过：保留 edge+time rank-aligned candidate mechanism，并转向 controlled fixed-length
  synthetic/matched experiment；
- Primary gate 未通过：撤回 edge+time 内部定位，只保留 Batch-100 已确认的完整 subtree representation
  mediation；
- 无论结果如何，跨数据集普遍性仍需 Reddit checkpoint 独立复现。
