# TGNN Mechanism Discovery

这个仓库用于受控诊断 TGNN 如何使用历史信息，不开发新 explainer，也不复用旧的
Operation-Aware 研究主张。2026-10-13 闭环确认了两个有明确适用范围的行为：冻结 TGAT 上的
**Sampling-Gated Historical Dependency Recomposition**，以及冻结 TGN replay 估计量上的
**Memory–Neighborhood Interference**。

2026-10-14 新增同口径 TGN 采样重组复现：相同 100 targets 和完整事件面板、等幅时间
controls、no-backfill、排除边界事件对。TGN excess 中位数 0.01234，区间
[0.00192, 0.04207]，72/100 为正；有信号，但**未通过 median ≥0.10 的完整复现门槛**。
严格保留事件中位数 0.00707，69/100 为正。当前证据为有限的跨模型支持，不能把 TGAT
上强而稳定的重组泛化成所有 TGNN 的规律。见
[TGN 采样重组报告](explore_outputs/tgnn_mechanism_discovery/TGN_BOUNDARY100_REPORT.md)。

## 已实现的最小 pipeline

1. 严格加载 Wikipedia、TGAT checkpoint 和 QIEA recent-K sampler；
2. 对同一个真实历史事件只改变 timestamp，使它从 rank K+1 跨入 rank K；
3. 同时运行两个等幅、但不跨边界的时间移动 control；
4. 记录 logit、两跳 sampled occurrence/path 和 unique event set；
5. 对 smoke cases 计算 causal single-event deletion profile。删除发生在 Top-k 截断前，
   因此会从真实历史中 backfill，而不是留下 padding。

干预层的固定语义是：稳定重排 `(timestamp, event_id)` → 严格 `timestamp < cutoff` → 删除
事件 → recent `[-K:]` → 左对齐 padding。这与冻结 checkpoint 使用的 QIEA TGAT 一致。

## 运行

当前机器上经过验证的环境是 `TemGX`（CPU）：

```bash
PYTHONPATH=src /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.cli --config configs/wikipedia.yaml
```

不依赖 pytest 的结构回归测试：

```bash
/home/chenruizhang/.conda/envs/TemGX/bin/python tests/run_tests.py
```

默认结果写入：

`explore_outputs/tgnn_mechanism_discovery/results/sampling_cliff_smoke.json`

## 当前证据等级

- TGAT behavior：在 Wikipedia 与 Reddit 两个冻结 dataset/checkpoint setting 中确认；完整感受野、
  no-backfill、non-boundary 和 matched-K 检查均完成。
- TGAT mechanism：lower historical packet、content–lag binding 与 root historical query 得到
  activation-level 定位和路径充分性支持；不声称唯一自然因果机制。
- Equifinality：原预注册的 RBO prevalent-decoupling 假设未成立；NL1 版本只是定义敏感的少数表型。
- TGN：prospective 80-case holdout 通过两个预注册门槛，支持 Memory–Neighborhood Interference，
  尚未做跨数据集复现。
- TGN 采样重组：新增 100-case 匹配复现有较弱信号，原定强度门槛未通过；与上面的
  memory-interference endpoint 分开报告。运行入口为 `sampling_cliff.tgn_boundary`，配置为
  `configs/tgn_wikipedia_boundary100.yaml`，35/35 回归检查通过。

2026-10-13 历史闭环结论见
`explore_outputs/tgnn_mechanism_discovery/FINAL_CLOSURE_REPORT.md`，独立审计见
`explore_outputs/tgnn_mechanism_discovery/FINAL_EVIDENCE_AUDIT.md`。机器可读证据矩阵位于
`explore_outputs/tgnn_mechanism_discovery/results/closure_summary.json`。
