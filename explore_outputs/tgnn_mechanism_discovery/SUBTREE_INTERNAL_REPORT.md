# Candidate Subtree Internal Patching

日期：2026-10-13。状态：post-hoc 20-case mechanism localization pilot。该 pilot 后续已按
`PREREG_SUBTREE100.md` 扩展至 100 cases；确认性扩展结果见 `SUBTREE100_REPORT.md`。

## Question

Batch-100 已确认 candidate 的 lower-layer neighbor/subtree representation 能稳定中介 Top-k crossing 后的
dependency-profile 重组。本实验继续打开这个 representation，区分 candidate 自身 raw node、其 lower
historical edge features、time encodings 与有效位置 mask。

## Structural fact discovered before expansion

Wikipedia checkpoint 使用的 node feature matrix 为全零：shape `(9228, 172)`，nonzero fraction 为 0。
因此：

- candidate raw node feature 不可能在该 checkpoint 中区分 candidate 与 displaced；
- lower-layer neighbor node sequence 的 raw features 也全为零；
- candidate subtree representation 实际由 lower historical edge features、time encodings、mask 和模型
  aggregation 形成。

Raw-node patch 作为结构性零对照保留，但不把其零效果当成一般 TGAT 规律。

## Intervention

在两层 TGAT 中定位 probe root 的 candidate-neighbor batch，并只修改 candidate 对应 row：

- raw candidate node；
- lower historical edge features；
- lower time encodings；
- edge + time；
- edge + time + mask；
- 完整 lower-history bundle。

Donor 与 recipient 的 lower histories 属于不同事件，component-only patch 按 recent-K rank 移植，因此是
hybrid diagnostic，不是自然历史 replay。每个 non-boundary deletion condition 都重新捕获匹配 donor。

## Reconstruction gates

- recorder/self-patch logit identity：全部通过；
- 每次 inference 的 lower AttnModel call count：严格为 4；
- full subtree inputs 重建 donor lower representation：最大误差 0；
- full subtree deletion profile 与上一阶段 top-level representation patch：最大误差 0；
- 在全零 node features 下，edge + time + mask 与完整 history bundle profile：最大误差 0。

这些 gates 说明 lower hook 定位正确，并且内部输入分解闭合。

## Results

| Lower-layer patch | Absolute distance reduction median | Bootstrap 95% CI | Positive targets |
|---|---:|---:|---:|
| Raw candidate node | 0.0000 | [0.0000, 0.0000] | 0/20 |
| Historical edge features only | 0.0114 | [-0.0205, 0.0281] | 13/20 |
| Time encodings only | -0.0024 | [-0.0147, 0.0139] | 9/20 |
| Edge + time | 0.0266 | [0.0084, 0.0554] | 16/20 |
| Edge + time + mask | 0.0448 | [0.0186, 0.0822] | 18/20 |
| Full history bundle | 0.0448 | [0.0186, 0.0822] | 18/20 |

## Interpretation

当前证据支持：candidate 通过一个 lower-layer **historical packet** 进入上层预测。这个 packet 联合编码：

- candidate 发生前的交互 edge attributes；
- 这些交互相对 candidate 时刻的时间排列；
- 有多少历史位置有效；
- lower-layer aggregation 的非线性组合。

单独移植 edge 或 time 没有稳定总体效果；edge+time 联合后出现恢复，加入 mask 后闭合到完整 subtree
representation。不能从这些 normalized-L1 hybrid patches 推断 factorial interaction，也不能把 mask 单独称为
根因：当 donor/recipient 历史长度不同，mask-only patch 会把 recipient padding 与 donor validity 混合，缺乏
自然反事实含义。

## Mechanism hypothesis after this stage

> Recent-K boundary admission 会把 candidate 在其自身时刻形成的 historical packet 带入 root aggregation；
> 该 packet 改变其他、未被交换历史事件的条件作用。该行为不是由 raw node identity、顶层 root-lag 或
> 顶层 attention-weight 单独移植所解释。

## Decision

不直接把 component-only hybrid ablations 扩到 100。下一步优先做受控诊断：

1. 固定 lower-history 长度与 timestamps，只改变 historical edge-feature content；
2. 固定长度与 edge content，只改变时间排列；
3. 在 matched full-history cases 与 padding cases 分层；
4. 在 Reddit checkpoint 复现完整 representation mediation，再决定是否迁移内部结论。

只有受控序列能把“history content”“temporal arrangement”和“available history count”从相关输入中分开。

机器可读结果：`results/wikipedia_subtree20.json`。
