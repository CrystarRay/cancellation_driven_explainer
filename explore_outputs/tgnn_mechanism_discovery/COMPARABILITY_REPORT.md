# Comparability report

本目录已完成一个 candidate-only smoke pilot，但没有产生性能或普遍性结论。

计划冻结以下比较原则：

- 同一数据集内使用相同 checkpoint、target query、数据预处理和 inference configuration；
- Sampling 主实验固定 `K=10`，K sweep 只能作为后续 robustness，不能替代主结果；
- crossing 与 control 使用同一事件、端点、特征和时间移动幅度；
- TGN frozen-memory intervention 与 chronological replay 分开命名和报告；
- direct intervention profile 是主要历史依赖证据，stochastic explainer 是次要读数；
- Wikipedia 与 Reddit 分开报告，不把多个 perturbations/seeds 当成独立 targets；
- synthetic 与 real-data evidence 不做数值合并。

已知来源边界：旧 `LLM_Counterfactual_for_gnn` 工作区包含多个不一致的 TGAT sampler
实现。新实验选择冻结 checkpoint 对应的 QIEA recent-neighbor sampler，并通过实际 sampled-ID
trace 验证，不能从另一个 prefix-sampling 实现迁移 checkpoint 或结论。

旧项目中的 displacement-aware addition pilot 只证明较大 addition sets 经常改变 sampled context；它使用
20% exact-budget additions，且 TGN 是 frozen structural oracle。它不能作为本计划的 minimal boundary
crossing 或 chronological memory compensation 证据。

## 已执行 pilot 的可比性

- 模型、checkpoint、K=10、两层结构和数据在所有条件中完全冻结；
- crossing 和两个 controls 使用同一历史 event ID、端点和 feature，只改变 float32 timestamp；
- 三个 paired contrasts 的 timestamp 移动幅度严格相等；
- no-op overlay 与 native sampler 的 logit 和 trace identity gate 已通过；
- controls 的 sampled occurrence/path 在三个 smoke cases 中均完全不变；
- dependency profile 使用截断前删除和合法 backfill，与 QIEA 原生截断后 mask 明确区分；
- deterministic repeat 的数值 payload 完全一致。

尚未满足：足够 target 数、预注册排除规则的完整实现、第二数据集、target-level bootstrap、K robustness。
因此当前 JSON 只可用于确认 pipeline 和筛选假设，不可用于声称 Sampling Cliff 普遍存在。

## Batch-100 update

Wikipedia 已完成 100 个 distinct target/context cases、完整 profile panel 和 target-level summary。
当前 estimand 明确限制为 admissible context-node-diverse observed positive-event queries。Wilson 区间
是描述性区间，不外推为完整 event-generating process 的 iid 推断。

尚未完成第二数据集、K robustness、negative queries 或 mechanism-specific ablation。因而可以把
Sampling-gated Historical Dependency Switching 作为值得继续的候选现象，但仍不能声称跨数据集普遍性。

Fixed-window masking 是机制诊断对照，与 primary history deletion-with-backfill 不是同一 estimand。
前者固定已选 Top-k window 后产生 padding，回答 context-conditioned marginal response；后者从历史中
删除事件并合法回填，回答历史反事实。两类数值分开报告，不作方法性能比较。

## 2026-10-14: TGN boundary replication update

本节及 `TGN_BOUNDARY100_REPORT.md` 记录最新扩展；上文的 pilot/pending 状态为历史记录。
该轮和 TGAT fixed-window full-panel non-boundary diagnostic 使用相同 100 个 target/root/
candidate/displaced tuples，并在 100/100 案例使用完全相同的 event-ID 测量面板。Effect
符号统一为 baseline−masked，与旧 TGN memory replay 的效应符号分开。

TGN 使用自身 graph-attention recursion；TGAT lower source self-recursion 不被虚构到 TGN
trace 中。相同的 retiming/controls、mask-after-K/no-backfill 和 non-boundary readout 保持
测量口径一致。每个目标使用固定 baseline query state，所有干预共享该状态。

TGAT primary median 0.13440（100/100 positive）；TGN 0.01234，CI
[0.00192,0.04207]（72/100 positive）。TGN 未达到事先冻结的 median≥0.10 强度门槛。
严格保留事件结果同样较弱，不能用含 boundary pair 的更强结果替代 primary。

这是同一数据集、同一批结构案例上的模型设置比较；模型参数与状态也随模型改变，不能
解释为只改变架构的因果效应。没有建立第二个 TGN checkpoint/数据集或所有 TGNN 泛化。
