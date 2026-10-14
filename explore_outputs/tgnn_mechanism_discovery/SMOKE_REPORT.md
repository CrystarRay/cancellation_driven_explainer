# Wikipedia Sampling Cliff smoke report

日期：2026-10-13。证据等级：**candidate evidence**。

## 实验合同

- frozen TGAT，2 layers，recent `K=10`，dropout 0；
- 同一真实历史事件从 `b-h` 移到 `b+h`，两侧 controls 为 `b-3h→b-h` 与
  `b+h→b+3h`；三个时间差严格相等；
- 排除 boundary timestamp tie、target 另一 root 同时变化、candidate/displaced 平行边和
  candidate 另一端点附近的额外 boundary；
- direct dependency profile 只取四个条件 trace 中 occurrence multiplicity 最高的 8 个事件，
  使用真实删除后 backfill 的 signed logit effect；
- 输出 JSON：`results/sampling_cliff_smoke.json`。

## 初步结果

| Target | Crossing `|Δlogit|` | Occurrence diff | Unique-event diff | Profile cosine distance | Profile normalized L1 | 解释 |
|---:|---:|---:|---:|---:|---:|---|
| 134075 | 0.6138 | 24 | 2 | 0.7893 | 0.7117 | 强 prediction + dependency switch 候选 |
| 135200 | 0.1212 | 14 | 12 | 0.2381 | 0.4094 | 中等 switch 候选 |
| 135379 | 0.0073 | 64 | 2 | 0.0207 | 0.1321 | prediction 稳定、path 重组明显，但 direct dependency 改变较弱 |

三个案例的 outside/inside controls 都没有 occurrence/path 变化。它们的 normalized-L1 profile
距离分别不超过 0.0901、0.0200 和 0.0390；crossing 则为 0.7117、0.4094 和 0.1321。

## 当前判断

值得继续扩大 Sampling Cliff pilot，但理由不是“已经发现 prediction–explanation decoupling”：

1. 两个案例显示 crossing 相对 controls 同时放大 prediction 与 direct dependency change；
2. 一个案例显示很小 prediction change 与很大 path occurrence change，但 direct deletion profile
   只发生较弱变化。这提示“computation-path switching”和“functional dependency switching”必须
   分开定义，不能把 sampled path 变化直接当成解释变化；
3. 三个 target 不能估计 prevalence，也不能支持机制规律或新颖性主张。

下一轮最重要的是先扩到足够多的干净 root-boundary cases，并把 path-only、dependency-switch、
prediction-jump 三种 regime 分层，而不是立刻加入随机 explainer。

## 已发现并修正的混杂

初次 smoke 中两个案例的 candidate/displaced 是同一节点对上的平行事件，会在两个端点同时跨界。
这些结果已废弃，case builder 现在会自动排除它们；当前表格与 JSON 均为修正后的结果。

