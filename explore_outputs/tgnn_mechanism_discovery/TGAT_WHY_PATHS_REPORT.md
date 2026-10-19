# TGAT Why：历史内容、归一化聚合与 root 状态融合

日期：2026-10-14。仅研究 TGAT。Wikipedia 与 Reddit 各 100 个既有冻结案例，全部完成。

## 当前可以回答的 Why

**Recent-K admission 把不同的历史表示纳入计算，并可同时改变 root 的下层历史状态。保留事件的
删除响应取决于这些表示构成的聚合背景，所以它们本身未变，响应仍可以改变。**

本轮将这个解释定位得更具体：在两个冻结设置中，移植 candidate 的 **Value 路径**都能较稳定地
恢复跨界前的删除响应；单独移植 candidate Key 或投影后的 Query，没有稳定的总体恢复。
Root 状态通过 attention residual 和后续 merger 参与恢复，不能将旧 `root_query` 结果全部
解释为 query/key 匹配的作用。这是充分计算路径证据，尚未建立唯一或最小自然机制。

## 一个已有计算原理就能解释的基础

对单个 attention head，在保持 Q、其他 K/V 不变的简化条件下，令

\[
h=\sum_j\alpha_jv_j.
\]

删除 B 并对剩余权重重新归一化，有

\[
h_{-B}=\frac{h-\alpha_Bv_B}{1-\alpha_B},\qquad
\delta_B=h-h_{-B}=\frac{\alpha_B}{1-\alpha_B}(v_B-h).
\]

因此 B 的删除响应依赖整体背景 h。即使 B 的 value 和跨界前后的基线权重不变，替换其他
事件的 value 也可以改变 B 的响应。实际 TGAT 还包含多层递归、LayerNorm、merger 和
预测非线性，且真实 event mask 可改变更多中间状态；以上公式用于说明基础原理，不是
整个 TGAT 的精确响应公式，也不证明重新归一化在真实模型中占主导。

一个可重复的解析示例：recent-3 选择 `[A,B,C]` 或 `[X,B,C]`，模型只做均匀平均。
固定 values `A=0,B=2,C=0,X=6`，并让 X 以严格等幅时间步跨过 A 的采样边界：

| | 跨界前 | 跨界后 |
|---|---:|---:|
| B 的基线权重 | 1/3 | 1/3 |
| B 的 no-backfill 删除效应 | 2/3 | -1/3 |
| C 的 no-backfill 删除效应 | -1/3 | -4/3 |

保留事件的 NL1 excess 为 0.75，两侧时间 control 均为零。如果保持固定分母、将被测 value
置零，则两种上下文的 B 响应都为 2/3。这个示例说明：**粗粒度的重组现象可以由普通归一化
聚合产生，不能把现象出现本身视为一种尚无解释的新机制。** 示例是解析 sanity check，
不与真实 TGAT 实验数值合并，也不构成真实模型重新归一化通路的消融实验。

示例及代码：
[JSON](results/normalized_mean_boundary_example.json)、
[生成脚本](runs/tgat_why_paths/normalized_mean_example.py)。

## 为什么必须拆开旧 root_query

源码显示，`AttnModel.forward(src, ...)` 的 src 是 root 的下层历史状态，同时进入：

1. `w_qs`：生成 attention 的匹配 Query。
2. `LayerNorm(fc(A V) + Q_raw)`：未投影的 Query 作为 residual。
3. `merger(attention_output, src)`：独立的 root 特征融合输入。

所以旧 `root_query` patch 改动三条通路。Candidate 的完整 token 则同时进入 `w_ks` 与
`w_vs`，其中 token 包含 lower historical representation、raw edge feature 和 root lag encoding。
Value-only 的效果不能单独当作 lower historical representation 的贡献分解；后者的作用
已有独立 representation/subtree patch 证据。

本轮分别移植这些投影输入、attention residual 及 merger 输入。其他计算保持 recipient 状态，
每个 deletion 重新捕获匹配的 donor，保留 event-ID 与 slot 对齐；未修改 vendor 或 checkpoint。

## 路径拆分结果

读数是 **D(outside, inside) − D(outside, patched_inside)**，D 为 deletion-profile NL1。
正值表示向跨界前恢复。**它不是 crossing-minus-time-control 的 dependency excess。**

所有分解使用既有 joint-path 的 fixed-window non-boundary panel：原 20-event 面板去除边界对
后，每例正好 18 个事件。配置名虽包含 `full_panel`，本 runner 的 panel 明确来自旧 joint-path
与 batch100 文件；本轮没有将新的 200-case 路径拆分扩展到完整感受野。

| 移植路径 | Wikipedia 距离减少中位数 | 正向恢复 | Reddit 距离减少中位数 | 正向恢复 |
|---|---:|---:|---:|---:|
| Candidate Key only | 0.00027 | 52/100 | 0.00087 | 51/100 |
| **Candidate Value only** | **0.05048** | **88/100** | **0.03647** | **85/100** |
| Candidate Key + Value | 0.07541 | 94/100 | 0.05917 | 97/100 |
| Projected Query only | -0.00008 | 47/100 | 0.00050 | 55/100 |
| Attention residual only | 0.00138 | 64/100 | 0.00642 | 68/100 |
| Merger root input only | 0.00049 | 60/100 | 0.00886 | 68/100 |
| 两条 root bypasses | 0.00250 | 63/100 | 0.01835 | 69/100 |
| 三条 root paths | 0.00461 | 70/100 | 0.02004 | 70/100 |
| Candidate K/V + 三条 root paths | 0.12065 | 99/100 | 0.14650 | 99/100 |

Key-only 的描述性 median bootstrap 95% 区间：Wikipedia [-0.00234,0.00250]，
Reddit [-0.00510,0.00361]。Projected-Q-only 对应 [-0.00095,0.00016]、
[-0.00030,0.00299]。两者都跨零；这不能证明这些路径无关或没有条件性作用。

Value-only 的区间分别为 [0.03859,0.07152]、[0.02081,0.04506]。其原始 L1 距离减少
中位数分别为 0.30840、0.20278，87/100、86/100 为正。恢复信号不只出现在归一化指标中。
Value-only 保持 recipient 的 attention 权重计算；两个 root bypasses 同样不改变匹配分数。
100/100 案例的相关 attention 距离不变量也经复核。

额外的描述性 paired contrasts（探索性，不作独立确认检验）：

| 距离减少的逐例差 | Wikipedia median [95% interval] | Reddit median [95% interval] |
|---|---|---|
| Value − Key | 0.05064 [0.03242,0.06892] | 0.03064 [0.02314,0.04280] |
| Value − projected Query | 0.05327 [0.04187,0.07283] | 0.03473 [0.01972,0.05312] |
| Root bypasses − projected Query | 0.00197 [0.00045,0.01310] | 0.02189 [0.01236,0.03177] |

## 联合恢复不是一致的协同放大

对旧 raw profiles 做事后 2×2 分解：E11 为自然 inside，E01 恢复 root 状态，E10 恢复
candidate，E00 联合恢复，Eout 为自然 outside。逐事件计算：

\[
C=E_{01}-E_{00},\quad S=E_{10}-E_{00},\quad
I=E_{11}-E_{10}-E_{01}+E_{00},\quad R=E_{00}-E_{out}.
\]

自然变化精确满足 `E11−Eout=C+S+I+R`。旧文件再分析与新文件复算均保留完整事件向量。

交互项沿自然变化方向的投影，在 Wikipedia 59 正/41 负，在 Reddit 41 正/59 负；
投影中位数分别约 0.0067 和 -0.0218。交互 L1 非负且明显非零，但不能据此宣称一致正 synergy。
这个向量分解依赖所选 hybrid corners；有符号投影可为负或超过一，不能称为自然因果贡献百分比，
也不能相加不同项的中位数。分析的事后性质已写入执行协议。

## 当前证据支持和仍未回答的部分

目前更具体的解释是：

> Recent-K 触发历史 token 替换；进入 token 的内容经 Value 通路改变聚合背景，保留事件的
> 删除效应随背景改变。Root 的下层历史状态还经 residual/merger 调制下游响应。
> 单独恢复顶层匹配 Query 或 candidate Key，并不足以稳定恢复这些案例的原有依赖模式。

归一化聚合提供基础的可能机制；新实验支持 Value 和 root-state 融合是实际 TGAT 的充分恢复
通道。Value-only 不等于所有 attention 无关，因为 masked inference 仍会重新归一化权重；
它也不能将变化唯一归因于 decoder 非线性。单独路径的恢复量不能相加成贡献分解。

仍需区分实际模型中 mask 重新归一化、LayerNorm、merger/decoder 非线性及递归状态变化各自
是否必要；尚无自然历史可达性、唯一机制或新 targets 的事前强弱预测证明。不能把这轮结果
称为完整的 Why，也不能仅凭它声称新机制或 temporal-specific 规律。

## 完整性、复现和范围

- 38/38 回归检查通过，包括 query 与 bypass 隔离、mask 条件下的路径重建、raw factorial
  加法恒等式及原有 TGAT 行为检查。
- 两个数据集各 3-case smoke、各 100-case full follow-up 全部完成，无样本替换。
- K+V 精确重建原 content+time；三条 root paths 精确重建原 root-state patch；五条路径
  精确重建原 joint patch。200 个案例全部 baseline/response reconstruction error 为零。
- Native recorder 与 extended self-patch 最大误差为零。Smoke 的 6 个案例在完整运行中
  全字段精确重复。
- 单线程重算相对旧文件的最大原始 effect 差异为 Wikipedia 5.25e-6、Reddit 3.93e-6，
  均在预定的跨运行 1e-5 范围；fresh reconstruction 的 1e-6、native identity 的 1e-7
  bounds 未改动。
- 单独算术脚本重新计算距离、raw effects、bootstrap 及向量恒等式，并验证源码/input/archive
  hashes。这是仓库内部复核，不是第三方复现。
- Slurm 26000 COMPLETED，单 CPU 总计 9:02，峰值约 2.0 GiB；无训练。基于 commit
  `54b6353`，本轮改动的源码、测试及协议另有精确归档。命令、环境与进度均保留。
- 这些是已看过的 targets 上的探索性机制 follow-up，只有每个数据集一个 TGAT checkpoint，
  node features 均为零。Bootstrap 以 target 为单位描述固定样本，不假定事件流 iid。

复现入口：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  /home/chenruizhang/.conda/envs/TemGX/bin/python -m sampling_cliff.tgat_why \
  --config configs/wikipedia_full_panel.yaml \
  --input explore_outputs/tgnn_mechanism_discovery/results/wikipedia_joint_patch100.json \
  --output explore_outputs/tgnn_mechanism_discovery/results/wikipedia_why_paths100.json
```

运行 Reddit 时将上述路径的 `wikipedia` 替换为 `reddit`。

证据：
[执行协议](PREREG_TGAT_WHY_PATHS.md)、
[Wikipedia raw](results/wikipedia_why_paths100.json)、
[Reddit raw](results/reddit_why_paths100.json)、
[算术复核](results/tgat_why_paths_audit.json)、
[运行脚本](runs/tgat_why_paths/command.sh)、
[实现](../../src/sampling_cliff/tgat_why.py)。
