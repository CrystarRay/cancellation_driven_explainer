# Why 第一轮：拆开 query 的三条路径，并隔离最终 decoder

后续更新：第一轮后另行冻结并完成了[固定 affine decoder 下的 packet×query factorial](WHY_AFFINE_FACTORIAL_REPORT.md)。
两组均 20/20 超过预定数值 floor，支持部分交互已在顶层 root module 内形成。
下文保留第一轮当时的结果与下一步判断；后续检验单独报告，未改写成第一轮预定 endpoint。

日期：2026-10-16。状态：完成 bounded exploratory diagnostic；不是独立 holdout，
不声称已识别唯一自然机制。协议在本轮新干预输出前冻结，见
[PREREG_WHY_QUERY_PATHS.md](PREREG_WHY_QUERY_PATHS.md)。

## 现在能回答什么

现有 TGAT root-query patch 同时修改三条计算路径，因此它的恢复效果不能直接解释成
“query 改变了 attention 打分”。本轮将这三条路径拆开后发现：

1. 只恢复 projected query 的 attention-score 路径，在两个 setting 中均没有明确正向
   恢复证据。只移植顶层 attention weights 同样不能稳定恢复。
2. 恢复最终 merger 的 root-state skip input，在两个 setting 中都有正向 raw profile
   恢复证据。query 的作用包括将历史状态直接送入后续表示计算。
3. 尚不能认定 skip 或 residual 比 routing 普遍占主导：配对优势在 Reddit 未通过
   事先冻结的区间标准。不能把 Wikipedia 的更清晰结果推广成两数据集机制定律。
4. 用同一个局部 affine decoder 读取两侧历史和所有删除状态后，仍存在明显重组。
   最终 decoder 的非线性不是产生全部信号的必要条件；但线性化也明显改变效应，
   decoder 仍可能是重要调制因素。
5. candidate packet 与完整 query 的 signed deletion effects 存在非加性交互，联合
   恢复最有效。交互的精确发生层、方向规律和事前可预测条件仍待验证。

## 计算结构及假设

在实际 vendored TGAT 的顶层 attention 中，令 h 为 root 的下层历史状态，
x_i 为邻居历史表示、edge feature 和 lag encoding 拼接后的 token：

```text
q = concat(h, zero-edge, TimeEncode(0))
alpha = softmax((Wq q)(Wk x)^T / sqrt(d) + mask)
a = concat_heads(alpha @ Wv x)
u = LayerNorm(Wo a + q)
z = merger(u, h)
logit = decoder(z_source, z_destination)
```

同一个 h 同时通过 `(Wq q)`、LayerNorm 前的 `+q`、merger 的第二输入参与预测。
新事件进入采样窗口会改变被纳入的 token，也可经 TGAT 的 lower source self-recursion
改变 h。这提供了历史上下文改变其他事件删除响应的多条计算通路。

本轮定位的是：将某些 inside 路径换成 outside 路径后，哪些 profile 差异可以恢复。
这属于匹配删除条件下的计算路径干预；尚不是对自然机制必要性、唯一性或伤害性的证明。

## 冻结设计与核对

- Wikipedia、Reddit 各使用原 full-panel100 结果的前 20 例，保留原顺序。
- 冻结 checkpoint、两层、recent K=10；不训练，不改 vendor。
- 完整四条件 trace-union event panel，读数排除 candidate/displaced pair；
  删除使用 mask-after-top-K/no-backfill。
- Wikipedia 测量 1,584 个 event masks；Reddit 3,491 个，合计 5,075。
- 每个 baseline 和删除条件各运行完整自然 forward，捕获顶层输入及 decoder 两端
  embeddings。离线重算选定顶层 module，另一端使用 recipient embedding。
- outside donor 随对应事件删除重新捕获，不拿未删除 donor 代替删除条件 donor。
- 三条 query 路径执行所有七个非空组合；另测 packet、packet+完整 query、
  event-aligned attention weights。packet 包含 candidate 的下层历史表示、edge、lag。
- 所有分支做 self-transplant null；自然重算与完整模型一致；完整 query 和 packet+query
  对照已有 full-forward patch。最大 identity error 两组均为 9.54e-7，低于预定 1e-5。
- Wikipedia smoke case 与完整运行的对应 case payload 完全一致。回归检查 39/39 通过。

## 路径恢复结果

令 E 为逐事件 logit 删除效应向量。主读数为：

```text
raw restoration = ||E_outside - E_inside||_1
                - ||E_outside - E_patched_inside||_1
```

正值表示恢复，负值表示变差。以下均为 target-level 中位数；方括号为固定 seed、
10,000 次 target bootstrap 的描述性 95% 区间。不是 control-adjusted dependency excess，
不与旧 primary excess 数值直接比较。也不以两个中位数的比值作贡献百分比。

| 恢复路径 | Wikipedia raw reduction [区间] | 正向数 | Reddit raw reduction [区间] | 正向数 |
|---|---:|---:|---:|---:|
| Query → attention score | −0.0150 [−0.0276, 0.00135] | 7/20 | 0.0136 [−0.1402, 0.1285] | 12/20 |
| Query → pre-LayerNorm residual | 0.0783 [0.00393, 0.1243] | 14/20 | 0.2453 [−0.0158, 0.3784] | 14/20 |
| Root state → merger skip | 0.0465 [0.00363, 0.1099] | 17/20 | 0.1723 [0.0185, 0.4231] | 14/20 |
| 三条 query 路径一起恢复 | 0.1503 [0.00705, 0.2230] | 16/20 | 0.3507 [0.0121, 0.6963] | 14/20 |
| Candidate packet | 0.9072 [0.6406, 1.2557] | 19/20 | 1.5009 [1.3168, 3.0293] | 19/20 |
| Packet + 三条 query 路径 | 1.4265 [1.0819, 1.7866] | 20/20 | 3.5593 [2.4624, 4.4751] | 20/20 |
| 顶层 attention weights | −0.0374 [−0.0731, −0.00424] | 5/20 | −0.0973 [−0.2455, 0.4742] | 9/20 |

自然 raw L1 profile distance 中位数为 Wikipedia 1.5221、Reddit 3.7087。
NL1 次要读数中，packet+query 的距离减少中位数分别为 0.09664、0.16658；
full-query 为 0.00777、0.01379。不同 patch 的中位数不构成加性机制分解。

预定 paired route comparison：

| Paired raw advantage | Wikipedia 中位数 [区间] | Reddit 中位数 [区间] |
|---|---:|---:|
| Routing − residual | −0.10784 [−0.21137, −0.02445] | −0.13029 [−0.38582, 0.00160] |
| Routing − merge skip | −0.03571 [−0.19854, −0.0000042] | −0.12772 [−0.49369, 0.07428] |

因此，Wikipedia 支持 residual/skip 相对 routing 的恢复优势，但两者都没有在 Reddit
取得区间完全同向的优势；按冻结标准，跨 setting 的单一路径优胜结论为 **inconclusive**。
Wikipedia skip 的 paired 区间上界距离零仅约 4.2e-6，接近数值容差，应视为边缘结果。
主次读数和 raw signed effects 全部保留，没有因负向 case 更换样本。

## Packet × query 交互

在原始、有符号 event effect 上计算：

```text
I_e = E_packet+query(e) - E_packet(e) - E_query(e) + E_inside(e)
```

`sum_e |I_e|` 的中位数为 Wikipedia 0.32193 [0.18746, 0.65932]，
Reddit 1.45854 [1.28146, 1.84733]。每例均大于数值 gate。

这说明在当前 hybrid intervention 下，packet 与 query 对删除响应的作用不能加性
概括；L1 非负是定义使然，不代表所有事件都是正 synergy。也尚未区分这些交互在
softmax、LayerNorm、root merger、最终 decoder 各发生多少。

## 最终 decoder 线性化

固定自然 outside、未删除的两端 embeddings 作为唯一 anchor，计算最终 decoder 的
一阶 affine map。两种历史和全部 deletion 使用同一张 map，不为 inside 或单个删除
重新线性化。记自然重组向量 d、affine 重组向量 d_linear，精确保留 residual=d-d_linear。

| 逐 target 指标中位数 | Wikipedia [区间] | Reddit [区间] |
|---|---:|---:|
| `||d_linear||_1 / ||d||_1` | 0.60091 [0.53873, 0.72274] | 0.52647 [0.47307, 0.64589] |
| `||d-d_linear||_1 / ||d||_1` | 0.68308 [0.58814, 0.83779] | 0.68353 [0.59976, 0.75886] |
| `cosine(d,d_linear)` | 0.53067 [0.33343, 0.77814] | 0.76744 [0.60352, 0.83371] |

可说：换成这个固定 affine decoder 后，上游计算仍足以产生明显非零的删除响应重组。
不能说“上游解释了 60%、decoder 解释了 40%”；向量的 L1 范数不加性，且有抵消、方向
变化和 anchor 依赖。较大的 residual 也不支持忽略 decoder。

## 下一项真正有区分力的实验

当前更具体的候选解释是：**新事件的历史 packet 与 root 历史状态共同改变保留事件的
响应；root 状态同时参与 attention routing 和残差/merger 的表示变换，最终 decoder
进一步调制这些变化。** 这仍然是一组机制约束，不是完整的条件规律。

下一轮应先冻结下面的判别实验，再生成新结果：

1. 在同一个固定 affine decoder 下重测 packet×query factorial，判别交互是否已在
   decoder 前形成。本轮自然 affine 对照不等于已完成 affine factorial。
2. 分离 packet 的 key/value 通路，及 LayerNorm 与 merger 非线性；在选定通路两侧
   记录相同 event 的 signed response，寻找混合差分首次出现的位置。
3. 在可控且自然可达的小历史中操纵 packet/query compatibility，预先预测强、弱、
   消失条件，再在新 target/checkpoint 上检验。应同时比较 ordinary neighbor
   replacement，判别 temporal-specific 部分。

只有验证出可预测条件并据此修复具体解释错误，才能自然发展成机制驱动 explainer。
本轮没有测现有 explainer 是否失败，也没有证明重组损害预测，因而不据此设计稳定性正则。

## 产物与复现

- [Wikipedia raw](results/why_query_paths_wikipedia20.json)、[Reddit raw](results/why_query_paths_reddit20.json)
- [独立算术复核](results/why_query_paths20_audit.json)、[复核脚本](runs/why_query_paths20/audit.py)
- [执行命令](runs/why_query_paths20/COMMANDS.md)、[源码快照 manifest](runs/why_query_paths20/source_manifest.json)
- 实现：`src/sampling_cliff/why_query_paths.py`；测试：`tests/test_why_query_paths.py`。

结果保留 invocation、Python/Torch/platform、输入/config/checkpoint/data/source/protocol
hashes。资产通过只读路径 override 使用，并逐项验证与原 full-panel100 的 hash 一致。
两组运行耗时约 77 秒和 182 秒。原样本已被研究过，描述性 bootstrap 不自动构成
时间相关总体的 iid 推断；本轮没有完成跨模型、跨 checkpoint 或负查询验证。
