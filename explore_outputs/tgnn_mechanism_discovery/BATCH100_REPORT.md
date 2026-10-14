# Wikipedia Sampling Boundary Batch-100 Report

日期：2026-10-13。状态：**candidate evidence；不是论文结论或 novelty claim**。

## Outcome

正式 batch 使用预先冻结的 100 个 context-node-diverse positive-event targets。完整 test frame
包含 23,622 个 targets，其中 9,601 个至少有一侧通过严格 structure-only admission；去重后有
1,124 个有效 context nodes。最终 SHA256 selection 覆盖 target timestamp
`2,225,687–2,672,911`，source/destination 为 36/64。

所有有效案例都运行 20-event historical intervention-response panel，并强制包含 retimed 与
displaced boundary events。

## Preregistered primary result

Primary contrast：

`E_dep = NL1_cross - max(NL1_out_control, NL1_in_control)`。

| Metric | Result |
|---|---:|
| Median `E_dep` | 0.2172 |
| Bootstrap 95% CI | [0.1670, 0.2855] |
| `E_dep > 0` | 100/100 |
| `E_dep >= 0.1` | 78/100 |
| Primary continuation gate | Pass |

Matched controls 的 structural occurrence/path 全部不变；100 个 crossing 全部产生结构路径变化。
Prediction-jump excess `>=0.1` 出现在 62/100，crossing `|Δlogit|<=0.1` 出现在 32/100。

## Decoupling result

严格的 prediction–dependency decoupling candidate 只有 **1/100**，远低于预注册的 20/100 gate。
因此当前结果不支持把 Explanation–Prediction Decoupling 当作普遍现象或主要研究主张。

## Post-hoc mechanism decomposition

为了检查 primary signal 是否只是 retimed/displaced 两个事件必然交换造成的机械结果，进行了明确
标记为 post-hoc 的 panel decomposition：从 distance 中移除这两个 boundary events，只比较其余
最多 18 个事件。

| Metric | Result |
|---|---:|
| Non-boundary excess median | 0.1870 |
| Bootstrap 95% CI | [0.1478, 0.2497] |
| Non-boundary excess `>0` | 100/100 |
| Non-boundary excess `>=0.1` | 74/100 |

这说明 crossing 后其他历史事件的 intervention response 也会系统性重组，信号不只来自被交换的
两个事件。

但机制关系并不是简单的“路径变化越多，dependency amplification 越强”：

- occurrence difference 与 full dependency excess 的 Spearman `rho=0.009`；
- occurrence difference 与 non-boundary excess 的 `rho=0.074`；
- non-boundary excess 与 absolute prediction change 的 `rho=0.697`。

因此当前支持 **Sampling-gated Historical Dependency Switching**，但不支持普遍 decoupling，
也不支持以 occurrence 数量为基础的简单 multi-hop amplification claim。

## Reliability checks

- Native finder 与 no-op overlay：logit error 0，完整有序 trace exact match；
- 100 个 profile baseline identity error 最大值为 0；
- outside/inside controls 的 structural path difference 全部为 0；
- 冻结 manifest SHA256：
  `4934142756ba679a5dd62ecee3fd507724b065b3635b358e15106c516da98005`；
- 正式结果 SHA256：
  `a5f9b99749ea8ddf6726d275432f9b4943d7abce8d969687e1b27585ed85222a`；
- manifest 中前 10 个 targets 的 condition logits 与 trace metrics 重跑完全一致。

## Research decision

这个现象值得继续，但下一步不应直接包装成 Explanation–Prediction Decoupling，也不应立即声称
multi-hop amplification。更合理的下一问题是：

> 为什么一个 root Top-k event swap 会改变未被直接交换的其他历史事件的 intervention response；
> 哪些 attention、time encoding 和 shared multi-hop contexts 决定这种 propagated dependency
> restructuring 的强度？

按照预注册规则，因为 decoupling gate 失败，本轮不自动进入 Reddit replication。应先在 Wikipedia
上把 non-boundary propagation 的机制分解清楚，再决定是否以 dependency switching 而非 decoupling
为主张进行跨数据集复现。

