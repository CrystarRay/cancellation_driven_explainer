# TGN 采样门控历史依赖重组：同口径复现结果

日期：2026-10-14。100/100 冻结案例运行完成，Slurm 25999 正常退出。

**结论：在这个 Wikipedia TGN 设置中有跨界重组信号，但未通过预注册的完整复现门槛。**
排除进入/被挤出事件后的 dependency excess 中位数为 **0.01234**，95% bootstrap
区间为 **[0.00192, 0.04207]**，72/100 为正。信号与比例门槛通过，原定的中位数
至少 0.10 的强度门槛未通过。严格保留事件的结果同样较弱。

## 同口径比较

| 主读数：no-backfill、完整面板、排除边界事件对 | TGAT Wikipedia（已有） | TGN Wikipedia（本轮） |
|---|---:|---:|
| 案例数 | 100 | 100 |
| Excess 中位数 | 0.13440 | 0.01234 |
| 描述性 95% bootstrap 区间 | [0.11618, 0.14613] | [0.00192, 0.04207] |
| Excess > 0 | 100/100 | 72/100 |

两种模型使用相同的 target/root/candidate/displaced tuples。独立复算确认，**100/100
案例的完整 event-ID 面板也完全相同**，因此此处的差异不能归因于两个模型使用不同的
删除读数坐标。TGN 的递归结构与 TGAT 不同；实际路径分别按各自计算构建。
上述数值是两个冻结模型设置的比较，不是只改变架构的因果效应估计。

## TGN 的完整结果与敏感性检查

| 读数 | Excess 中位数 | 描述性 95% 区间 | >0 | ≥0.10 | 面板事件数中位数 |
|---|---:|---|---:|---:|---:|
| 全部事件，含边界事件对 | 0.06744 | [0.05275, 0.10714] | 96/100 | 42/100 | 86 |
| **Non-boundary，预注册主读数** | **0.01234** | **[0.00192, 0.04207]** | **72/100** | **32/100** | **84** |
| 跨界两侧都出现的严格保留事件 | 0.00707 | [0.00132, 0.03836] | 69/100 | 29/100 | 75 |
| 其中 occurrence/path 不变的保留事件 | 0.00695 | [0.00085, 0.03713] | 67/100 | 29/100 | 66 |

主读数有 23 个负 excess、5 个零 excess；没有更换或剔除案例。原始 L1 effect-change
的 control excess 中位数为 0.10759，71/100 为正；有 1 个案例的 NL1 excess 为正而
原始 L1 excess 非正。主读数两侧 profile 的最小 L1 norm 为 0.18204，全部 100 例均超过
1e-3，结果并非由接近零的主 profile 分母产生。路径不变子集有一例小 norm，仍保留在
次要分析中；该子集 99/100 的两侧 norm 均超过 1e-3。

这些结果支持：部分 TGN case 的保留历史响应会随 admission 改变；当前设置下存在较弱、
异质的样本级信号。含边界对的全部事件结果不能替代保留历史主读数。32/100 达到 0.10
只是预定 case threshold 的描述性比例，不是重新定义一个成功的 primary。

## 冻结设计

- 使用已有 Wikipedia TGN checkpoint，严格加载；两层 graph attention，recent K=10，
  两 heads，dropout=0，CPU 单线程、确定性运算，无参数更新。
- 重用已有 outcome-blind TGAT SHA256 manifest 的全部 100 个结构合格案例，并逐例重新
  计算 probe。TGAT 已看过这些 targets；本轮是匹配模型比较，未声称全新独立人群样本。
- candidate 时间四条件为 b-3h、b-h、b+h、b+3h。三组时间增量严格相等；跨界在指定
  root 产生一换一 admission，另一 root 不变，两个 control 的完整 sampled paths 不变。
- 每个目标使用 baseline chronological replay 得到的固定查询状态，全部四条件和 mask
  共享这一状态。初始化及批边界沿用已有 TGN 设置；本轮未把干预重放到查询状态中。
- 完整 panel 是四个自然条件实际 TGN 感受野的事件并集，不截断 Top-20。每次单事件
  mask 发生在 recent-K 选择之后，不补入旧事件。
- effect = baseline logit − masked logit；NL1 = sum|a-b| / max(sum|a|+sum|b|,1e-12)。
  Excess = crossing NL1 − max(outside-control NL1, inside-control NL1)。

全部门槛在首次 TGN boundary 输出前写入
[预注册](PREREG_TGN_BOUNDARY100.md)。先跑前 3 个 hash ranks 做工程检查，再跑同一
100 个案例；小规模结果与完整结果重叠，没有当作独立复现，也没有据此调阈值。

| 预注册完整门槛 | 本轮结果 |
|---|---|
| Median bootstrap 区间下界 > 0 | 通过：0.00192 |
| 至少 60% 案例 excess > 0 | 通过：72% |
| Median excess ≥ 0.10 | **未通过：0.01234** |
| 三项同时满足 | **未通过** |

## 实现与验证

TGN graph-attention encoder 没有 TGAT 的 source lower-layer recursive self-branch。
新增 TGN trace 模式，并逐个条件与真实模型 sampler 调用比对，不能将 TGAT trace
直接标为 TGN trace。缓存固定输入状态的推理保留 native source/destination/dummy 三行
计算及 decoder batch 形状；每个案例的四个自然条件和四个 mask 条件均与 native API 核对。

- 35/35 仓库回归检查通过，包含 TGN 实际递归 trace、no-backfill 与边界对排除检查。
- 400/400 自然条件的 trace 与实际计算完全吻合。
- 1,165,824 个实际 mask query contexts 通过 mask-after-K/no-backfill 检查。
- Native/overlay/cached logits、profile baselines、完整查询状态及 materialized state 的
  最大 identity error 均为 **0**，预定容差 1e-6 未修改。
- Smoke 的 3 个案例在完整运行中 conditions、effects、readouts 全部精确重复。
- 单独的算术复核脚本从原始 effects 重算 NL1、raw L1、excess 和 bootstrap 区间，并核对
  输入、配置、源码及归档 hashes；这是本仓库内部复核，不是第三方复现。
- Slurm 25999 总用时 17:25，峰值内存约 2.2 GiB。运行记录及环境保存在
  `runs/tgn_boundary100/`。源码、配置、预注册及 manifest 的精确副本随 raw result 归档。

## 解释范围

这轮为采样门控历史依赖重组提供**有限的跨模型支持**，同时揭示原 TGAT 强度门槛在该
TGN 设置上未迁移。当前证据不足以将 TGAT 上强而稳定的重组写成普遍 TGNN 规律。

尚未测试另一个 TGN checkpoint、第二个 TGN 数据集、其他 sampler 或负链接查询。
该结果不识别 TGAT/TGN 是否共享同一主导计算机制，也没有排除一般非线性邻居替换
作为解释。Bootstrap 区间以 target 为单位描述这批结构合格样本，不假设时间事件 iid。

## 复现与证据

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.tgn_boundary \
  --config configs/tgn_wikipedia_boundary100.yaml \
  --output explore_outputs/tgnn_mechanism_discovery/results/tgn_boundary100.json

/home/chenruizhang/.conda/envs/TemGX/bin/python \
  explore_outputs/tgnn_mechanism_discovery/runs/tgn_boundary100/audit.py
```

- [Raw 100 cases](results/tgn_boundary100.json)
- [算术复核结果](results/tgn_boundary100_audit.json)
- [Smoke 3 cases](results/tgn_boundary_smoke3.json)
- [冻结配置](../../configs/tgn_wikipedia_boundary100.yaml)
- [实现](../../src/sampling_cliff/tgn_boundary.py)
- [运行脚本](runs/tgn_boundary100/command.sh)
