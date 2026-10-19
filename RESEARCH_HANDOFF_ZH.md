# TGNN 历史信息利用机制：研究结果与待解决问题

> 用途：提供给其他 AI 或研究者讨论，无需阅读聊天记录。
> 实验记录日期：2026-10-13。
> 追加更新：2026-10-14 TGN 同口径采样重组复现，结果见第 19 节。
> 当前优先级：用已验证的历史作用抵消机制设计更好的explainer。第36节完成有符号成对交互解释器候选试验：成对预测与反事实选对在两数据集通过内部判据，事实选对未通过双数据集判据。第34–35节旧训练机制结论保持不变。
> 状态：已完成一轮受控诊断、跨数据集 TGAT 复现、机制定位及独立 TGN holdout 验证。
> 本文区分实际结果、解释假设和未来实验，不将候选机制或原创性判断当作已证实结论。
> 通俗总结见第29节；最新When条件见第32–33节，配对训练Why检验见第34节，方向/幅度/历史接口拆分见第35节，explainer候选见第36节。

## 1. 我需要讨论什么

我希望研究 **TGNN 如何利用历史信息进行预测**，发现具有明确发生条件和可解释计算机制的行为。

当前优先方向是冻结 TGAT 上的 **Sampling-Gated Historical Dependency Recomposition（采样门控的历史依赖重组）**。

目前已重复观察到行为，也定位了一些能够恢复该行为的内部计算路径。尚未充分解决的问题是：

1. 为什么会发生？attention 竞争、历史表示、root query 与下游非线性分别贡献多少？
2. 什么条件决定重组的强弱、方向和消失？
3. 已有 historical message contrast 能事先预测新 case 强弱，但如何超出普通 message replacement？
4. 这些结果超出一般非线性交互常识的研究价值在哪里？
5. 与已有 temporal sampling、事件交互及 memory explanation 工作相比，创新边界是什么？

请批判性判断，不要仅因为结果稳定或名称新颖就认定是新的机制发现。

## 2. 项目背景与范围

- 研究最初聚焦模型行为和机制。2026-10-17起，用户明确希望把机制证据用于更好的 Explainer；第36节开始方法候选探索。
- Operation-Aware 是之前另一个项目，本项目仅复用了必要模型、数据和基础设施，没有将其研究主张作为本项目贡献。
- 原始候选包括 Sampling Cliff、Memory Compensation、Explanation–Prediction Decoupling、Historical Influence Reactivation、Temporal Memory Dominance。
- 当前主线为 TGAT 的机制与发生条件。TGN 同口径复现已经完成，强度门槛未通过；
  TGN memory 干预保留为独立历史支线，当前暂不推进 TGN。
- Historical Influence Reactivation 尚未完成受控机制验证。

## 3. 核心行为：进入一个事件，改变其他事件的作用

### 3.1 通俗定义

一个历史事件跨过 recent-K 采样边界后，不仅替换一个邻居，还改变模型对其他保留历史事件的依赖。

以下只是示意，非真实 case 数值：

```text
原采样历史：A、B、C
预测 logit：0.6
删除 B 后：0.5
B 的删除效应：0.1

X 进入，替换 A：
新采样历史：X、B、C
预测 logit：0.6
删除 B 后：0.1
B 的删除效应：0.5
```

B 在两种历史中都保留，但模型使用 B 的方式改变了。

这个例子本身属于一般上下文交互，不能单独构成创新。我们实际验证的是：采样边界是否系统性触发这种变化，以及变化由哪些计算路径承载。

### 3.2 当前可支持的主张

> 在两个冻结 TGAT 数据集/checkpoint 设置中，一个局部 recent-K admission 会系统性重组保留历史事件的单事件删除响应。该结果超过等幅时间移动 control，在禁止回填并排除边界事件后仍存在。

这不是“所有 TGNN 都遵循的规律”，也不是保证预测保持不变的规律。

## 4. 模型、数据与样本选择

### 4.1 主实验模型

| 项目 | 设置 |
|---|---|
| 模型 | 冻结的两层 TGAT |
| 数据集 | Wikipedia、Reddit |
| checkpoint | 每个数据集各一个预训练 checkpoint |
| 主采样 | recent-K，K=10 |
| Attention | 两个 heads，product attention |
| Dropout | 0 |
| Node features | 两个设置均为全零 |
| 参数更新 | 无 |
| 解释测量 | 确定性逐事件删除，无随机 Explainer 搜索 |

### 4.2 样本选择

- 从最后 15% 时间段的 observed positive-event queries 中筛选。
- 只依据结构条件，不读取模型预测或干预结果。
- 用 SHA256 排序选择 case，并限制 context node 重复。
- 每个数据集冻结 100 个 case；运行后不因结果不漂亮而换样本。
- 排除无法形成干净单局部 crossing 的 case，例如历史不足、边界 ties、另一端点同时变化、candidate/displaced 平行边等。

因此，100/100 结果的分母是这个结构合格样本集，而非所有查询。

## 5. 干预设计与指标

### 5.1 Boundary crossing 与两个 control

固定同一目标预测、模型和真实历史事件，只移动该事件的时间。

```text
Outside control：b−3h → b−h，未跨界
Crossing：       b−h  → b+h，跨界
Inside control： b+h  → b+3h，未跨界
```

三次移动的 float32 时间增量相等。Crossing 产生指定 root 的一换一 membership swap；control 必须保持预期采样成员与路径。

“小扰动”在这里指局部等幅 timestamp retiming，不代表已经证明可任意缩小到零的数学不连续极限。

### 5.2 删除响应向量

TGAT 采用下面的符号：

```text
effect_H(e) = logit(H) − logit(H 删除或屏蔽 e)
profile_H = 所有被测历史事件的 effect_H(e) 构成的向量

NL1(a,b) = sum(abs(a−b)) / max(sum(abs(a))+sum(abs(b)), 1e−12)

dependency excess
  = NL1_crossing − max(NL1_outside_control, NL1_inside_control)
```

excess 为正，表示跨界带来的依赖变化大于等幅、不跨界的时间移动。

NL1 是归一化向量距离，不能直接解释为“因果贡献改变了某个百分比”；同时需要检查原始效应、向量范数及分母影响。

### 5.3 两种删除语义

| 语义 | 操作 | 用途 |
|---|---|---|
| Backfill | 在 recent-K 截断前删除，再重新采样 | 测量历史事件真正移除后对预测的影响 |
| Fixed-window/no-backfill | 在原采样窗口内 mask，不补入更旧事件 | 排除删除导致邻居替换的混杂 |

主 batch 最初使用 backfill；机制 patch 与严格控制采用 fixed-window。

### 5.4 测量 panel

- 原 panel 最多 20 个事件，强制包含 retimed/displaced pair，其余按四条件 trace occurrence multiplicity 选择。
- 此 Top-20 不是“最重要 20 个事件”，也不是完整解释。
- 完整 panel 覆盖四个基线条件两跳 trace union 中的全部独立事件。
- 完整 panel 不等于整个历史流，也不保证覆盖每次删除回填后新出现的所有事件。
- Non-boundary 指从读数中排除被 retime 和被 displaced 的两个事件。

### 5.5 原始 primary continuation gate

同时要求：

1. dependency excess 中位数的 fixed-seed bootstrap 95% 区间下界 >0。
2. excess >0 的比例至少 60%。
3. excess 中位数至少 0.1。

区间以 target 为单位，作样本内描述；时间相关事件不自动满足 iid 假设。

## 6. TGAT 行为结果

| 检查 | Wikipedia | Reddit |
|---|---:|---:|
| 原 Top-20 panel excess 中位数 | 0.2172 | 0.2785 |
| 原 Top-20 bootstrap 95% CI | [0.1670, 0.2855] | [0.2180, 0.3791] |
| 原 Top-20 excess >0 | 100/100 | 100/100 |
| 完整 panel excess 中位数 | 0.1838 | 0.2373 |
| 完整 panel excess >0 | 100/100 | 100/100 |
| Fixed-window 完整 panel excess 中位数 | 0.1526 | 0.1664 |
| Fixed-window non-boundary excess 中位数 | 0.1344 | 0.1500 |
| Fixed-window non-boundary 95% CI | [0.1162, 0.1461] | [0.1280, 0.1710] |
| Fixed-window non-boundary excess >0 | 100/100 | 100/100 |

解释：当前行为不由 Top-20 截断、跨界事件自身或 deletion backfill 单独解释。

还观察到：结构路径未改变的保留事件，其删除效应也会改变。单纯用多跳 occurrence 数变化解释强度的早期相关性很弱，不能据此宣称简单 multi-hop amplification。

## 7. Activation patching：操作与解释边界

### 7.1 Donor/recipient 的实际含义

- P−：candidate 尚未进入时的历史。
- P+：candidate 进入并 displaced 旧事件后的历史。
- 在 P+ 的指定 root 计算中，把 candidate 槽位的组件换成 P− displaced 槽位的对应组件。
- Root-query patch 则移植 P− root 的下层历史状态。
- 每个被删除事件的 donor 都在匹配的 deletion/mask 条件下重新捕获。

因此，这不是把“同一个 candidate 自身跨界前的状态”简单放回去，而包含 displaced→candidate 的 donor 状态移植。

### 7.2 恢复指标

```text
absolute distance reduction
  = NL1(profile_P−, profile_P+)
    − NL1(profile_P−, profile_patched_P+)
```

正值表示 patched profile 更接近 P−。这个指标与前面的 control-adjusted dependency excess 不同。

### 7.3 结果意味着什么

Patch 可以说明某条计算路径足以恢复部分变化。它不能自动说明：

- 该路径是唯一或最小自然机制。
- 原始变化必须经过该路径。
- 混合 activation 在真实历史中可达。
- 各 patch 的 NL1 中位数可相加成贡献分解。

## 8. TGAT 机制定位结果

### 8.1 下层历史表示及内部组件，100 cases

| Patch | Wikipedia 距离减少中位数 | 正向数 | Reddit 距离减少中位数 | 正向数 |
|---|---:|---:|---:|---:|
| 完整 lower historical packet | 0.0660 | 88/100 | 0.0539 | 86/100 |
| Lower edge only | 0.0234 | 71/100 | 0.0333 | 82/100 |
| Lower time only | −0.0010 | 46/100 | 0.0023 | 58/100 |
| Lower edge + time | 0.0436 | 75/100 | 0.0528 | 84/100 |
| Lower edge + time + mask | 0.0660 | 88/100 | 0.0539 | 86/100 |

Time-only 的总体区间跨零。由于 node features 全零，edge/time/mask bundle 可以重建完整 lower packet 效果；这不是 node feature 一般无关的证据。

### 8.2 Joint root path，100 cases

| Patch/检查 | Wikipedia | Reddit |
|---|---:|---:|
| Candidate content + time + root query 距离减少中位数 | 0.1207 | 0.1465 |
| 95% CI | [0.0936, 0.1452] | [0.1231, 0.1659] |
| 正向恢复 | 99/100 | 99/100 |
| Relative recovery 中位数 | 约 0.962 | 约 1.000 |
| Prediction/profile 连续恢复量 Spearman | 0.310 | 0.549 |

Wikipedia 12 个 packet-only 非正向 case 中，联合路径使 11 个变为正向。这个 failure-subset rescue 是描述性 follow-up，不能当独立确认样本。

### 8.3 完整 panel 前 20 个冻结 case

| Full packet patch | Wikipedia | Reddit |
|---|---:|---:|
| 距离减少中位数 | 0.0411 | 0.0660 |
| 95% CI | [0.0322, 0.0672] | [0.0490, 0.1036] |
| 正向数 | 19/20 | 16/20 |

机制恢复效果不只存在于原 Top-20 readout。

### 8.4 Attention-only 的负面结果

早期 Wikipedia 20-case 实验，把 P− 顶层 attention weights 按 event ID 对齐到 P+，保留 P+ values，并重新计算 aggregation：

- 距离减少中位数：−0.0002。
- 95% CI：[−0.0053, 0.0086]。
- 正向：10/20。

该特定 hybrid weight-only patch 单独不足以恢复。它没有排除所有 attention competition，更没有检验所有递归层 attention。

## 9. Content–lag binding 受控实验

### 9.1 设计

- 只保留 donor/recipient 下层历史都为 full-K、数量相同的 case。
- 下层 mask/count 固定，以 recency rank 对齐。
- 2×2：recipient/donor edge × recipient/donor time。
- Safe deletion panel 排除边界事件和两个 candidate subtree 内事件，避免删除本身改变待测 packet。
- 在原始删除效应上计算 factorial contrast：DD−DR−RD+RR。
- 分别测试 reverse、cyclic、seeded-random 配对扰动。
- 联合置换 token content/time/mask 应不变；只置换 edge 应与逆向置换 time 代数等价。

### 9.2 结果

| 检查 | Wikipedia | Reddit |
|---|---:|---:|
| 合格 case | 66/100 | 100/100 |
| Binding mismatch 超过安全数值界限 | 66/66 | 98/100 |
| Reverse mismatch NL1 中位数 | 约 0.0225 | 约 0.0148 |
| Raw factorial interaction L1 中位数 | 约 0.2579 | 约 0.2701 |

支持内容与时间配对影响删除响应。Time-only 总体弱，不代表时间配对无关。

Factorial L1 非负是定义使然，不能据此声称一致的正 synergy；有符号交互是混合的。

### 9.3 数值容差修订

原文出现 1e−6/2e−6 两种表述。正式执行中出现约 2.384e−6 的代数等价浮点差异，单线程也出现类似误差。

在完整行为输出生成前，一次性把 execution safety bound 改为 1e−5，保留原门槛通过率：Wikipedia 65/66、Reddit 99/100。全部通过 amended bound；行为距离约 1e−2。

这需要作为协议修订披露。信号远大于数值噪声，不等于原数值 gate 从未失败。

## 10. K robustness 与失败边界

同一批 100 个 target/root 在 K=5/10/20 下使用共同 panel 坐标：

| K | Excess 中位数 | 95% CI | Excess ≥0.1 |
|---|---:|---|---:|
| 5 | 0.2834 | [0.2342, 0.3221] | 87/100 |
| 10 | 0.1973 | [0.1382, 0.2391] | 72/100 |
| 20 | 0.1763 | [0.1326, 0.2512] | 69/100 |

- K10−K5 paired median：−0.0562，CI [−0.1239,−0.0035]。
- K20−K5：−0.1008，CI [−0.1779,−0.0442]。
- K20−K10：−0.0087，区间跨零。
- 只有 43/100 在三个 K 都通过 0.1 case gate；个体表现并不单调。

重要限制：target/root 相同，但 K-specific candidate/displaced pair 可以不同。这是 matched robustness，不是纯 K 因果效应。

另外，packet-only patch 有 Wikipedia 12/100、Reddit 14/100 非正向结果，不应隐藏这些失败。

## 11. Prediction–dependency decoupling：必须保留负结果

### 11.1 原预注册 RBO 定义

要求同时满足 prediction logit 变化 ≤0.1、不变号、RBO switch ≥0.5、switch control excess ≥0.25、两侧 profile L1 norm ≥1e−3。

- Wikipedia：1/100。
- Reddit：0/100。

没有通过“至少 20/100、值得作为主要现象”的标准。因此原始 prevalent-decoupling 主张不成立。

### 11.2 后续 NL1 equifinality

Protocol 两条件定义：logit 变化 ≤0.1 且 crossing NL1 ≥0.1。

| 定义/Panel | Wikipedia | Reddit |
|---|---:|---:|
| Protocol 两条件，Top-20 | 21/100 | 16/100 |
| Protocol 两条件，完整 panel | 24/100 | 16/100 |
| 后续 control-adjusted robustness，Top-20 | 16/100 | 12/100 |
| 后续 control-adjusted robustness，完整 panel | 21/100 | 15/100 |

后续版本加入同号、非退化 profile 和 control excess ≥0.1。其定义来源与原 protocol 不一致，不能称原预注册 primary。

### 11.3 Restoration quadrants 不是 prevalence

Wikipedia full-packet patch 曾出现：双恢复 67、仅 prediction 恢复 10、仅 profile 恢复 21、都不恢复 2；连续恢复相关约 0.166。

这些是 patch 是否“向参考状态靠近”的符号统计，不代表两个自然历史具有同一预测，也不能当作 equifinality 发生率。

## 12. 独立支线：TGN Memory–Neighborhood Interference

### 12.1 估计对象与设计

- 一个 Wikipedia TGN checkpoint，最终参数冻结。
- 从零初始化 Memory，使用最终权重 chronological replay。
- 两层、K=10、两 heads，原 event-ID batch size 200，memory update at start。
- 删除不把其他事件移入不同 batch。
- 目标来自最后 15% 时间段，按结构规则选最近可见事件，event-ID gap ≤5000，hash 冻结选择。

每例比较三种状态：原始 replay、Frozen Memory 下仅邻域删除、从删除前 snapshot 移除事件并 chronological replay。

TGN 与 TGAT 的 effect 符号约定不同，请勿混用：

```text
Frozen effect = logit_frozen_deleted − logit_original
Total replay effect = logit_replay_deleted − logit_original
Memory increment = logit_replay_deleted − logit_frozen_deleted

Total replay effect = Frozen effect + Memory increment
```

这个加法恒等式不代表两条路径可独立线性分解；memory increment 在邻域已删除的条件下定义。

### 12.2 Pilot 与 prospective holdout

| Regime | Discovery 20 | Holdout 80 | 合计 100 |
|---|---:|---:|---:|
| Compensation | 10 | 26 | 36 |
| Amplification | 6 | 37 | 43 |
| Direction reversal | 2 | 12 | 14 |
| Neighborhood-null | 2 | 5 | 7 |

分类容差 1e−6，先识别 neighborhood-null，再识别方向反转，再比较总效应和 Frozen 效应绝对值。

Holdout80：

- 76/80 的绝对 memory increment >0.01。
- 中位绝对增量 0.1648，bootstrap CI [0.1340,0.2218]。
- Magnitude/prevalence gate：至少 60/80 超过 0.01，且 median-absolute CI 下界 >0.05，通过。
- Heterogeneity gate：compensation 和 amplification 各至少 10%，通过。
- Identity errors 全部为零。

### 12.3 限制与命名

支持该冻结 replay 设置中存在显著且异质的 Memory–Neighborhood Interference。

不能把所有情况叫 Memory Compensation，也不能推断 Frozen Memory 总是足够或总是不足够。

Zero-memory/final-weight replay 不是训练时 Memory 重建。选取最近可见事件限制了对长链传播的论断；pilot 中 materialized memory 恰好两个节点变化，不能据此宣称已发现多事件 compensator chain。

此外，Frozen/Replay 差异本身还不是完整 factorial 路径交互证明。若继续该支线，应加入 memory×neighborhood 2×2、独立 checkpoint/数据集与更长传播间隔。

## 13. 文献核查与 novelty 风险

以下为已检索的最接近工作；“未找到同一实验”不构成全球首次证明。

| 工作 | 已知内容 | 与本项目的关系 |
|---|---|---|
| [TGAT](https://arxiv.org/abs/2002.07962) | 时间编码与递归 attention 聚合 | 上下文相关性是架构已有性质 |
| [FLASH](https://arxiv.org/html/2504.07337v2) | 历史采样限制、adaptive sampling、预测表现 | “采样影响结果”已有充分先例 |
| [MemExplainer](https://arxiv.org/html/2607.07716v1) | Topology attribution 与 Memory backtracking | “事件通过 Memory 和邻域起作用”不能算新主张 |
| [Feature-induced Information Flow](https://arxiv.org/html/2606.27201v2) | Event-induced flow、高阶事件相关、冗余导致单次删除无效 | 最接近事件交互直觉，必须正面对比 |
| [ST-TGExplainer](https://arxiv.org/html/2605.19822v1) | Stability/transition 交互及条件冗余 | 提醒历史信息组合与冗余已有研究 |
| [MemFreezing, ICML 2025](https://proceedings.mlr.press/v267/dai25j.html) | 记忆扰动持续、传播及响应抑制 | TGN 机制选题存在近邻先例 |
| [CoDy](https://arxiv.org/abs/2403.16846) | 动态图历史事件反事实搜索 | “删除历史改变预测”已有方法研究 |

当前没有找到直接复现以下完整命题的论文：单事件 recent-K crossing 使其他保留历史的删除效应系统性重组，经过等幅 retiming、non-boundary/no-backfill 控制，并通过 lower packet/root-query 干预定位。

但审稿人仍可能认为这只是 softmax 竞争、表示变化和非线性预测的预期行为。真正需要补强的是可预测的条件规律与排他性机制证据。

## 14. 为什么发生：当前解释与竞争假设

### 14.1 当前证据支持到哪里

candidate lower packet 和 root historical state 参与了重组；content–lag binding 有作用；联合恢复这些状态能恢复大部分 profile。

尚没有证明某个具体机制占主导，也没有证实 root-query 的变化在所有 case 都由 candidate admission 单独引起。

### 14.2 待判别的解释

| 假设 | 预测 | 主要缺口 |
|---|---|---|
| H1：Attention 归一化竞争主导 | 固定相关 attention 计算后重组显著下降 | 既有顶层 weight-only patch 较弱；需更完整且可解释的固定方案 |
| H2：进入表示与 query 的匹配主导 | 表示差异/匹配变化越大，重组越强；query×candidate 有特定交互 | 现有联合 patch 只说明充分路径，未证明必要性 |
| H3：下游非线性主导 | 相同聚合扰动在不同局部预测状态产生不同删除效应 | 尚未隔离 aggregation 与 decoder 非线性 |
| H4：历史支持和内容–时间组织主导 | 等量匹配和绑定操作能控制强弱 | 现有 mask 差异仍可能与事件内容混合 |
| H5：一般邻居替换即可解释 | 非时间的 matched replacement 有相近重组 | 缺少能识别 temporal-specific 部分的比较 |

这些是假设，不是新实验结果。

## 15. 下一阶段建议：原因、条件、可预测性

以下是待讨论方案，尚未执行。

### 15.1 明确区分三种问题

1. 充分性：恢复 M，能否恢复 profile？已有部分结果。
2. 必要性：控制或切断 M，现象是否减弱/消失？仍需补。
3. 条件规律：运行 deletion profile 前，能否预测哪些 case 强、弱或无效？仍需补。

### 15.2 竞争机制干预

- 建立 query×candidate 的受控 factorial，而非从多个 NL1 中位数是否相加推断交互。
- 比较 attention、value、query、decoder 不同通路的单独及组合控制。
- 对每类 hybrid 干预明确 estimand 和 off-manifold 风险，并设置 self-patch/null control。
- 单独设计 ordinary neighbor replacement、静态 attention 或单层模型参考，检验 temporal-specific 部分。

### 15.3 发生条件

优先考察在干预结果生成前可获取的变量：

- admitted/displaced 历史表示差异及方向。
- 它们与 root query 的匹配分数变化。
- 既有 attention 集中度与有效邻居数。
- 下层有效历史支持、内容冗余与 content–lag compatibility。
- 局部预测层对聚合状态的敏感性。

需主动操纵变量或建立受控匹配，不能将事后相关性叫因果条件。不要使用已经包含 deletion outcome 的变量预测同一 outcome。

### 15.4 新数据上的预测检验

- 用已看过的 case 形成候选规则。
- 冻结变量、阈值、主要 endpoint 与失败处理。
- 在未看结果的新 targets，最好新 checkpoint 上提前预测。
- 同时报 raw effect-change、NL1、控制 excess，检查归一化是否影响结论。
- 验证强/弱/零或反向案例，保留失败，不只扩大漂亮样本。

### 15.5 最小合成实验

构造可控历史，固定目标和绝大部分事件，仅改变进入事件的下层内容、lag pairing、query compatibility 或历史支持；检查是否能重复触发与消除重组。

成功标准应包括：机制预测先于结果、替代机制控制、可重复消失条件，以及与真实数据 case 的对应。

## 16. 证据等级和剩余限制

| 结论 | 当前等级 |
|---|---|
| 两个冻结 TGAT 设置中存在受控历史依赖重组 | 有重复行为证据 |
| Packet/root-query 是恢复重组的充分计算路径 | 有 activation-level 支持 |
| 唯一机制、必要机制、自然可达机制 | 未建立 |
| 可预测的发生条件 | 未建立 |
| Temporal-specific、超出一般 attention 的部分 | 尚需判别 |
| 原始 prevalent RBO decoupling | 未通过原标准 |
| NL1 equifinality | 定义敏感的少数表型 |
| TGN 干预差异 | 在冻结 Wikipedia replay estimand 的 prospective holdout 通过 |
| 跨模型家族统一规律 | 未建立 |
| 全球首次发现 | 未建立 |

样本不是所有查询的随机样本；没有 negative-query 验证。TGAT 每个数据集只有一个 checkpoint，node features 全零，没有跨训练 seed、其他 sampler 或架构复现。

模型/trace/reconstruction gates 已执行，结构回归测试 32/32 通过。但这些检查不替代外部复现或统计设计。

实验仓库目前无 Git HEAD、文件仍 untracked；结果与 assets 有 hashes，但完整代码/配置/环境状态尚需版本固化。

## 17. 提供给另一个 AI 的具体任务

请输出：

1. 对当前主张最强的三个反对意见，指出哪些结果仍可由普通非线性或测量定义解释。
2. 与 FLASH、MemExplainer、Feature-induced Information Flow 的逐项区别，区分已读证据与推断。
3. 两到三个可证伪的机制假设，逐个列出支持预测、反证预测、必要对照。
4. 一个按信息增益排序的实验序列；优先少量能区分机制的实验。
5. 发生条件的 operational definitions，以及不使用结果泄漏的 holdout 验证方式。
6. 哪些结果足以支持论文，哪些结果意味着应缩小或放弃方向。

请不要仅建议增加数据集、更多 case 或新 Explainer。也不要将“恢复广泛上层输入后输出恢复”本身当成完整机制解释。

## 18. 原始证据索引

所有路径相对仓库根目录。完整实验目录：`explore_outputs/tgnn_mechanism_discovery/`。

| 内容 | 文件 |
|---|---|
| 总闭环报告 | [FINAL_CLOSURE_REPORT.md](explore_outputs/tgnn_mechanism_discovery/FINAL_CLOSURE_REPORT.md) |
| 独立审计 | [FINAL_EVIDENCE_AUDIT.md](explore_outputs/tgnn_mechanism_discovery/FINAL_EVIDENCE_AUDIT.md) |
| 机器可读汇总 | [closure_summary.json](explore_outputs/tgnn_mechanism_discovery/results/closure_summary.json) |
| 原始行为预注册 | [PREREG_BATCH100.md](explore_outputs/tgnn_mechanism_discovery/PREREG_BATCH100.md) |
| 闭环协议 | [CLOSURE_PROTOCOL.md](explore_outputs/tgnn_mechanism_discovery/CLOSURE_PROTOCOL.md) |
| 受控实验及容差 amendment | [PREREG_CONTROLLED_SUBTREE.md](explore_outputs/tgnn_mechanism_discovery/PREREG_CONTROLLED_SUBTREE.md) |
| Matched-K | [MATCHED_K_REPORT.md](explore_outputs/tgnn_mechanism_discovery/MATCHED_K_REPORT.md) |
| TGN holdout | [TGN_REPLAY_BATCH100_REPORT.md](explore_outputs/tgnn_mechanism_discovery/TGN_REPLAY_BATCH100_REPORT.md) |
| 科学变更记录 | [SCIENTIFIC_CHANGELOG.md](explore_outputs/tgnn_mechanism_discovery/SCIENTIFIC_CHANGELOG.md) |

主要 raw JSON，位于上述目录的 `results/`：

```text
wikipedia_batch100.json / reddit_batch100.json
wikipedia_full_panel100.json / reddit_full_panel100.json
wikipedia_full_panel100_fixed_window.json / reddit_full_panel100_fixed_window.json
wikipedia_subtree100.json / reddit_subtree100.json
wikipedia_joint_patch100.json / reddit_joint_patch100.json
wikipedia_controlled_subtree100.json / reddit_controlled_subtree100.json
wikipedia_full_panel_subtree20.json / reddit_full_panel_subtree20.json
wikipedia_matched_k100.json
tgn_replay_batch20.json / tgn_replay_batch100.json
```

代码入口：`src/sampling_cliff/`。指标定义见 `dependency.py`；汇总见 `closure_analysis.py`；TGN 分类与 replay contrast 见 `tgn_batch_replay.py`。

注意：旧阶段报告可能仍写着 candidate/pending，应以 raw artifacts 和最终汇总核对。独立审计中的部分“缺少 Spearman、旧 strict_frozen 命名”是历史审计发现，最终 analyzer 已补连续相关并分开两种 equifinality 口径。

## 19. 2026-10-14：TGN 同口径采样重组复现

用户选择先检验同一个现象能否跨 TGAT/TGN 成立。复用 TGAT Wikipedia 的 100 个结构冻结
target/root/candidate/displaced tuples；两模型完整事件面板逐例完全一致。固定 TGN 查询
状态，仅测 crossing、两个等幅时间 control、no-backfill 单事件 mask 和保留历史响应。
TGN trace 按实际 graph-attention recursion 构建，并验证没有 TGAT 的 source self-recursion。

| 读数 | TGN excess 中位数 | 描述性 bootstrap 95% 区间 | >0 |
|---|---:|---|---:|
| 完整 panel、排除边界事件对（primary） | 0.01234 | [0.00192, 0.04207] | 72/100 |
| 严格保留事件 | 0.00707 | [0.00132, 0.03836] | 69/100 |
| 路径不变的保留事件 | 0.00695 | [0.00085, 0.03713] | 67/100 |

沿用预注册 median≥0.10、positive≥60%、median CI 下界>0 的完整门槛。
TGN 通过后两项，但未通过强度项。主读数 32/100 达到 0.10，23 个为负，5 个为零；
全部保留，没有换样本或改阈值。对应 TGAT primary median 为 0.13440、100/100 为正。

这为现象提供有限跨模型支持，但尚不能将 TGAT 上强而稳定的重组当作 TGNN 普遍规律。
本轮没有把既有 memory-interference 结果混入证据，也没有识别共享主导机制。

35/35 回归检查、400 条件真实 trace 核对及 1,165,824 个 mask context 检查通过，最大
identity error 为零；3 个 smoke case 在完整运行中精确重复。源码/配置/协议副本归档，
环境及 hashes 保存。实验没有 Git commit，但本轮实现有 content-addressed source archive。

详见 [TGN_BOUNDARY100_REPORT.md](explore_outputs/tgnn_mechanism_discovery/TGN_BOUNDARY100_REPORT.md)、
[预注册](explore_outputs/tgnn_mechanism_discovery/PREREG_TGN_BOUNDARY100.md)、
[原始结果](explore_outputs/tgnn_mechanism_discovery/results/tgn_boundary100.json)、
[算术复核](explore_outputs/tgnn_mechanism_discovery/results/tgn_boundary100_audit.json)。

## 20. 2026-10-14：仅推进 TGAT Why，拆分实际计算路径

用户决定暂时不推进 TGN。新增 Wikipedia、Reddit 各 100-case TGAT 路径诊断，继续使用
旧 joint-path 的固定 18-event non-boundary/no-backfill panel。既有 targets 已看过，本轮是
探索性机制 follow-up。没有将该面板冒称 full receptive-field。

代码审计澄清：原 `root_query` patch 修改的是 root 的 lower historical state，其同时进入
projected Query、attention residual 和 merger 的 root 输入，不能全部称为 query/key 匹配。
本轮分开三条 root 路径，同时分开 candidate Key/Value。

| Patch | Wikipedia 距离减少中位数 / 正向数 | Reddit 距离减少中位数 / 正向数 |
|---|---|---|
| Candidate Key only | 0.00027 / 52 | 0.00087 / 51 |
| Candidate Value only | 0.05048 / 88 | 0.03647 / 85 |
| Projected Query only | -0.00008 / 47 | 0.00050 / 55 |
| Root residual + merger 输入 | 0.00250 / 63 | 0.01835 / 69 |
| Candidate K/V + 三条 root 路径 | 0.12065 / 99 | 0.14650 / 99 |

所有计数分母为 100。距离减少为 outside-reference profile NL1 的恢复量，和行为主读数的
control-adjusted excess 不同。Key-only、projected-Q-only 的 median 区间均跨零；Value-only
区间均在零上方，且 raw L1 读数也正向。Value-only 保持 recipient attention 权重计算不变。

原始响应的 2×2 事后分解显示，root×candidate 交互沿自然变化方向的投影正负混合：
Wikipedia 59 正/41 负，Reddit 41 正/59 负。因此不支持用“统一正 synergy”解释联合恢复。

基础 Why 可以由归一化聚合直接说明：对简化单头 attention，
`δ_B = α_B/(1−α_B) × (v_B−h)`。B 的删除效应依赖整体背景 h；另一个 token 的 value
改变即可改变 δ_B。一个 recent-3 均匀平均的解析示例也能产生保留事件 excess=0.75，
不与 TGAT 数值合并。这个粗粒度现象本身不能作为尚无解释的新机制。

当前支持的具体解释：admission 换入历史内容，Value 改变聚合背景，root residual/merger
调制下游响应，从而改变保留事件的条件删除响应。尚未区分真实 TGAT 中重新归一化、
LayerNorm、merger/decoder 非线性和递归状态各自的必要性；不声称唯一自然机制。

38/38 回归检查通过；200-case 三组路径重建、native/self-patch 误差均为零；6 个 smoke
case 在完整运行中精确重复。内部算术复核验证了响应、bootstrap、向量恒等式及 hashes。
Slurm 26000 COMPLETED，9:02。源码/测试/协议归档，基于 commit `54b6353`。

详见 [TGAT_WHY_PATHS_REPORT.md](explore_outputs/tgnn_mechanism_discovery/TGAT_WHY_PATHS_REPORT.md)、
[执行协议](explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_WHY_PATHS.md)、
[算术复核](explore_outputs/tgnn_mechanism_discovery/results/tgat_why_paths_audit.json)。

## 21. 新 contexts 的事前历史属性预测（2026-10-14）

用户授权尝试识别一个能预测 crossing 强弱的历史属性。本轮只检验一个事先选择的属性：
incoming 与 departing event 的 lower-history representation 经顶层 Value 投影后的差异，
按 outside 时 departing event 的逐 head attention 加权，并用 outside 全窗口 message norm
统一归一化。仅计算 outside 条件和 incoming 节点在 outside cutoff 的历史，不使用 inside
输出、deletion、预测跳变或梯度作为特征。这是 learned message contrast，不是时间组织指标。

两个数据集旧 100 cases 作 development；排除已有 manifest 的 contexts 和 targets，按原
structure-only SHA256 优先级选择各 100 个新 contexts。全部 200 个新 scores、组阈值、
回归 predictions 先于任何新 deletion outcomes 锁定。Wikipedia 排除旧 218 contexts/249
targets；Reddit 排除旧 100/100；与已有同数据集 case artifacts 也无重叠。

主读数是完整感受野 non-boundary/no-backfill NL1 crossing excess，保留两个等幅时间 controls。

| 新案例 | History score Spearman rho [95% CI] | 低/高 score 组 outcome 中位数 |
|---|---:|---:|
| Wikipedia，100 | 0.5206 [0.3497,0.6655] | 0.0762 / 0.1970 |
| Reddit，100 | 0.4160 [0.2245,0.5862] | 0.1096 / 0.1773 |

两边均通过预定 rho≥.30、相关区间下界>0、高减低中位数区间下界>0 的 continuation gate。
Raw L1 与 intersection-retained 面板同样保留正相关。新 cases 的 outcome 中位数为
0.1338/0.1380；没有对失败、负数或小值换样。

**关键限制：** full-token contrast 同样能预测，rho=0.4941/0.4841；event/time/attention
baseline 加入 history 后 MAE 改善 0.00233/-0.00004，两边区间都跨零。不能据此认定
历史组织拥有独立的额外预测价值，也未证明 Recent-K×多层 history 的特有效应。

当前结论是已有一个事前预测候选；仍需匹配总体 replacement 幅度，检验历史组织或共享祖先等
更具体属性，并通过干预验证方向/强弱变化。本轮未做此类干预，不继续自动扩大 feature 搜索。
共享历史事件/端点、单 checkpoint、相同 test 时间段等边界仍在；这是新 query contexts 的
预测，不是新模型或未来时间泛化。

41/41 检查通过，4 smoke cases 精确重复；独立脚本复核所有 feature/outcome 算术、selection、
prediction lock 顺序、bootstrap、source/archive/input hashes。Slurm 26002 COMPLETED，
19:29，单线程，约 2.07 GiB；没有 TGAT 训练、TGN 实验或 vendor 修改。

详见 [预测报告](explore_outputs/tgnn_mechanism_discovery/TGAT_HISTORY_PREDICTION_REPORT.md)、
[冻结协议](explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_HISTORY_PREDICTION.md)、
[事前预测锁定](explore_outputs/tgnn_mechanism_discovery/results/tgat_history_prediction_lock.json)、
[独立算术复核](explore_outputs/tgnn_mechanism_discovery/results/tgat_history_prediction_audit.json)。

## 22. 匹配 replacement 幅度的历史组织干预（2026-10-14）

按用户授权，检验在 scalar replacement size 接近时，lower-history event–lag 配对是否仍
改变 crossing response。使用第 21 节的 100+100 contexts 做已看过的 exploratory follow-up，
不是 untouched holdout。只在 entering event 的一个 lower attention 分支重排 encoded lags；
event content、lag multiset、mask/count、当前 edge feature、root lag 和 weights 固定。

每例最多 64 个确定性 permutations，仅用 baseline activation geometry，匹配 original 的
full Value-gap、outside attention 加权的 Value-gap、Key-gap norm，误差都≤2%；加权 Value
向量变化至少 5%。在合格项中选方向变化最大者，并在两个 inside 时间点 native 重验 caliper。
所有选择和面板先于新 deletion outcomes 锁定。Wiki 70/100、Reddit 81/100 合格；其他保留
排除理由，没有放宽阈值或按 outcomes 换 permutation。

主面板为两侧 crossing 都保留的 root event IDs，排除 boundary pair 与 A/X lower-history
事件；实际大小 Wiki 9–19、Reddit 11–19。所有 deletion 均 no-backfill，逐例验证 treated
packet 未变。这比之前完整 non-boundary 面板更窄，数值不能直接混为同一估计量。

主 interaction 为逐事件 raw deletion vector 上的 organization × crossing 差分，再用其
mean absolute norm 减最大等幅时间 control norm，单位 logit/readout，不是 NL1 百分比。

| 数据集 | Full effect median [95% CI] | Frozen-message median | Paired full−frozen median [95% CI] |
|---|---:|---:|---:|
| Wiki，70 | 0.00710 [0.00584,0.00927] | 0.00611 | 0.00075 [0.00013,0.00156] |
| Reddit，81 | 0.00583 [0.00460,0.00719] | 0.00408 | 0.00096 [0.00069,0.00156] |

Frozen-message comparator 在每个 condition/organization 缓存两个 root 的原始顶层输入，
保留原 trained top attention、LayerNorm、mergers 和 decoder，仅在 deletion 时冻结所有
lower representations/root states，并在顶层 mask 该事件。Baseline 与 native 重建误差为零。
它保留普通 aggregation/renormalization 和非线性，是计算路径对照，不是另训的一层模型。

**两个预定 gates 都未通过。** Full median 未达 .01 且 >.01 仅 24/70、17/81（要求≥60%）；
paired amplitude increment 虽区间下界>0，但未达预定 .005。不能将非零解释为 strong synergy。

**幅度相近不代表事件级模式相同。** `I_full−I_frozen` crossing 向量 mean-abs median 为
0.00798/0.00595；减去各自时间 control 后为 0.00455 [0.00297,0.00514] 与
0.00330 [0.00241,0.00401]。这是已保留向量读数的描述性汇总，不替换 primary gates；支持
该计算对照下的 path modulation，尚未得到能预测增强/抑制方向的历史条件或独特自然机制。

Joint permutation null effect 最大约 1.66e−6/7.88e−7；native/replay identity、safe packet、
untouched top inputs 误差均为零；joint/inverse equivalence 最大≤2.39e−6。45/45 检查及独立
算术审计通过，4 smoke cases 精确重复，所有 source/input/archive hashes 与锁定顺序复核。
初次 26007 因 NumPy event ID 序列化中止，未生成 behavioral outcomes；只修复 int 转换，
失败源码/logs 保留。26008 COMPLETED，6:34，单线程、约 2.02 GiB，无 model training/TGN。

该干预为局部分支 activation rebinding，可能 off-manifold；scalar norm 匹配近似且不固定
向量方向/attention matching。Matched subset 按输入选择，不能当作自然 prevalence。
下一研究缺口仍是具体 historical property 的方向预测及新 cases 验证；不能把本轮 gate
失败改称普遍正 amplification，也不能因幅度接近便称 multilayer history 完全无关。

详见 [组织干预报告](explore_outputs/tgnn_mechanism_discovery/TGAT_ORGANIZATION_MATCH_REPORT.md)、
[冻结协议](explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_ORGANIZATION_MATCH.md)、
[选择锁定](explore_outputs/tgnn_mechanism_discovery/results/tgat_organization_match_lock.json)、
[算术审计](explore_outputs/tgnn_mechanism_discovery/results/tgat_organization_match_audit.json)。

## 23. 带符号历史路径预测与定向反转（2026-10-14）

用户要求继续完成下一轮实验。本轮只检验一个固定候选：同一保留事件经不同 lower-history
路径传递的变化，乘以顶层得分对该路径的敏感度后，带符号合成能否预测 crossing response？
使用已知的一阶 Jacobian 近似，不拟合系数、不翻转 predictor 方向，也不声称这是新算法。

旧 contexts 各取 20 作描述性 development；另外各选 100 个全新 query contexts，排除全部
已有 selection 中的 contexts 和 targets。Wiki 排除 318/349 个旧 contexts/targets，Reddit
排除 200/200。所有 features、readout panel、permutation 与 focal B 在任何新 full-query
deletion outcome 前锁定。面板为 crossing 两侧保留的 root events 与 A/X lower-history
祖先事件之并集，排除 A/X；Wiki 9–37、Reddit 15–37 events/case。该 targeted 面板包含
shared/deep ancestors，与第 22 节 safe root panel 及第 21 节 full panel 均不同。

对每个 B，先做仅顶层删除、下层历史表示固定的 replay，得到 frozen 直接效应。对该 replay
分别计算 root historical state、neighbor-Key、neighbor-Value 梯度，再在各个一层历史分支
局部删除 B，得到局部状态差。梯度乘状态差并求和，是历史路径部分的一阶预测。Root 路径
含 projected Q、residual 与 merger 输入，不能全叫 attention Query。Root/Key/Value
预测项可相互增强或抵消；coherence 是这些预测项的代数描述，不是另一个独立验证。

**三个 endpoint 分开：** `d=baseline logit−masked logit`；完整 signed crossing change
`C=d_inside−d_outside`；历史路径 residual `R=C−C_frozen`；绝对重要性变化为
`|d_inside|−|d_outside|`。主 gate 针对 R，不能把 R 成功直接称为完整重要性预测。

| 全新 query sets，各 100 | R 方向准确率 [95% query-cluster CI] | 完整 C 方向准确率 | 绝对重要性变化方向准确率 |
|---|---:|---:|---:|
| Wikipedia | 88.9% [87.1,90.6]，1590 meaningful /2332 events | 91.2% | 88.7% |
| Reddit | 89.8% [88.2,91.5]，1665 meaningful /2189 events | 93.6% | 91.4% |

方向准确率只针对实际目标绝对值≥.01 logit 的 events；每组 100 contexts 都有 meaningful R。
所有事件仍保留在 MAE、三分类与 raw profiles 中，bootstrap 按完整 query 重采样。
R case-mean MAE 为 .02970/.02200；相比逐路径幅度保留、方向随机化的对照，MAE 改善
.03844 [.03197,.04554] / .03446 [.03041,.03873]，自然方向 gate 两边通过。完整 C 的
MAE 相对 frozen-only 改善 .02056 [.01555,.02603] / .02003 [.01693,.02333]。

**How 不能简化为 Value。** 仅 Value 预测 R 的方向为 65.1%/35.3%；root+Key 为
68.8%/81.8%；三类路径联合为 88.9%/89.8%。诊断子面板上的实际 Value/root restoration
方向预测约 93%/90%，支持近似项对应具体计算路径。旧 Value-only 88/100、85/100 的
恢复实验是改变 entering packet 后恢复整组 profile，与本轮删除保留 B 的路径分解不是同一
干预/指标；不能视为贡献比例或把两个百分比直接比较。

定向干预只改变 X 的一个 lower-history 分支中的 event–lag 配对；三种 replacement gap
norm 都匹配≤2%，加权 Value 向量变化≥5%，内容与 lag multiset 固定。先预测最多八个
合格 permutations 的所有 B，再锁定最强预测反转；没有预测反转则选最大预测 shift。
实际删除时按 EVENT ID 保持每个幸存事件的 lag 配对，避免删除导致数组移位而另改历史。

| 新案例 | 合格干预 | 预选反转 | 实际对应反转 [95% CI] | 定向 gate |
|---|---:|---:|---:|---|
| Wikipedia | 88/100 | 43 | 10/43=23.3% [11.6,37.2] | 失败 |
| Reddit | 98/100 | 42 | 10/42=23.8% [11.9,38.1] | 失败 |

两边预选数量均超过要求的 20，失败原因是成功率不足，不是覆盖不足。目标必须在原始和
rebound 两侧都≥.01 并符合事先预测符号；中性和错误结果都算失败。所有 matched cases
中实际 shift≥.01 的方向准确率为 50/58=86.2%、52/59=88.1%，但不足以可靠预测反转。
反转失败分类为 outcome 后描述性诊断，未改 gate：Wiki 原始中性10、rebound中性4、
原始符号错6、rebound符号错13；Reddit 对应6/3/9/14。不能据此断言具体非线性原因。

预定四条件的 raw profiles 全部保留。Outcome 后增加的描述性汇总显示，历史 residual
crossing norm median 为 .03968/.03914；减去较大等幅时间 control 后的 casewise excess
median 为 .03412 [.02776,.04194] / .03371 [.03073,.03913]，均100/100为正。这不是新
continuation gate，不与第 22 节 organization×crossing interaction 的数值混用。

**证据范围：** 本轮预测需同时使用 outside、inside 未删除的 baseline、顶层删除 replay、
以及局部一层删除计算；不使用待预测的 full masked-query logit。它是部分模型计算的一阶
近似，不是仅凭原始历史的简洁规律，也不是第 21 节那种 outside-only 预测。方向近似能
解释自然 response，但反转干预失败；尚未建立可靠控制、Recent-K×多层 history 特有的
自然机制、独立于普通非线性聚合的新颖性，或跨 checkpoint/架构泛化。数据集与 checkpoint
和 test-frame 不变，历史事件/端点仍可能重叠，激活级重配时间可能 off-manifold。

51/51 回归检查通过，覆盖 separate Key/Value replay、有限差分、空窗口 native padding、
coherent ancestor deletion、窄路径 restoration 及 feature planning 禁止 full masked-query。
4 smoke cases 完整重复，baseline identity 误差0；exact local recomposition 最大误差
3.34e−6/2.86e−6，joint-null 最大1.91e−6/1.61e−6。重建 identity 是 outcome 后验证，
没有冒充一阶预测。独立脚本重算路径项、selection、锁定顺序、cluster metrics/CI、
route clamps、时间 controls、反转成功与全部固定 gates，并验证65个归档文件及输入 hashes。
Slurm 26024 COMPLETED，16:30，单计算线程、峰值约2.12GiB；本轮没有失败主运行、模型
训练、vendor 修改或 TGN 实验。

详见 [路径方向报告](explore_outputs/tgnn_mechanism_discovery/TGAT_PATH_DIRECTION_REPORT.md)、
[冻结协议](explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_PATH_DIRECTION.md)、
[预测锁定](explore_outputs/tgnn_mechanism_discovery/results/tgat_path_direction_lock.json)、
[独立算术审计](explore_outputs/tgnn_mechanism_discovery/results/tgat_path_direction_audit.json)。

## 24. Aggressive gate×clock 反证与有限反转 oracle（2026-10-15）

研究者明确批准三步方案：直接检验普通替换解释、诊断反转失败、只有强机制得到支持时才
继续新的100+100历史条件验证。先于新off-diagonal outcomes冻结全部协议/阈值/预算。
本轮复用第23节的100+100已看过contexts，是新counterfactual follow-up，不是新holdout。
新源码独立，旧source artifacts和模型资产未改动。

主实验拆开两个变量：root样本名单gate=旧/新，X时间=四个原等幅条件，共8格；每格均有
完整删除和删除时冻结lower states的读数。强制名单同时作用于顶层与lower root-state
分支，其他递归查询仍用native recent-K；只允许timestamp严格早于cutoff的事件。删除
在固定名单后mask/pad，无backfill。它是same-A/X、fixed-clock admission对照，不代表
所有普通GNN或所有可能的邻居替换。

固定面板为自然root保留事件与A/X lower ancestors之并集，再取全部8格field交集并排除
A/X。Wiki2331 readouts、每例9–37；Reddit2189、每例15–37。比第23节只少1个Wiki
readout；所有full/frozen/time cells用相同B面板，不按outcome筛事件。

定义d(g,t)=baseline logit−masked logit。自然crossing C=d(1,t2)−d(0,t1)，普通强制换入
G=d(1,t1)−d(0,t1)，关门时间变化T=d(0,t2)−d(0,t1)，交互I=[d(1,t2)−d(0,t2)]−G；
逐事件验证C=G+T+I。每个recursive vector=full vector−frozen vector。主读数是I_recursive
的mean-abs norm减去两侧等幅时间interaction controls中较大者，单位raw logit/readout。

| 原100例 | 自然完整C norm中位数 | 固定时间G norm中位数 | C/G cosine中位数 | C/G NL1中位数 | 主excess中位数[95% CI] | >.01 |
|---|---:|---:|---:|---:|---:|---:|
| Wiki | .04926 | .04658 | .9911 | .06895 | −.000089 [−.000362,.000367] | 13/100 |
| Reddit | .05558 | .05782 | .9946 | .05431 | −.000083 [−.000309,.000107] | 2/100 |

**两组强度gate均失败。** 预定要求median≥.01、至少60/100 cases>.01、median区间下界>0。
Recursive I norm本身为.00490/.00461，但时间controls也有类似幅度；不能拿未减control的
非零效应救援结论。自然recursive C norm=.03968/.03914，fixed-clock G_recursive
norm=.03718/.03876，说明多层历史参与并不等于时间×gate有额外强机制。

固定时间换入同一事件已得到与真实crossing接近的依赖变化模式。Cosine接近.99不是解释
99%的因果比例，不证明严格等价或所有时间机制不存在；少数cases的额外效应保留。当前
证据更支持采样换入触发的一般上下文变化，不能将行为名字当作TGAT特有新机制。

第二条线在原先冻结最多64个permutations中检查所有通过原input screen与两个inside
时点≤2% norm calipers的候选，保持≥5% weighted-Value-vector change、移动至少半数
有效slots、event-ID-coherent lag assignment。Wiki有2102个合格candidate/query pairs，
Reddit3111；原最多8候选分别648/747 pairs。没有放宽阈值。Exact local-state replay用作
真实outcome计算，以native full query校验每例oracle选择及原锁定选择，不能叫forecast。

| 原先预测反转的固定cases | 原锁定成功 | 固定原B，旧候选事后最优 | 旧候选任意B事后最优 | 全部合格池任意B最优 |
|---|---:|---:|---:|---:|
| Wiki，43 | 10/43 | 10/43 | 28/43 | 30/43 |
| Reddit，42 | 10/42 | 12/42 | 18/42 | 21/42 |

全部100例中有限池能使某个B反转的为35/100、25/100，均存在相应control-qualified
反转。原选B在原候选中能反转的为10/100、14/100。保持B时换重排补救空间有限；改变B
选择有更多机会，但这是outcome-informed能力，不是新预测成功率，也不是任意历史干预
下反转的全局上界。反转要求两侧R绝对值≥.01且符号相反；与完整C及绝对重要性分开。

**Stage C按协议跳过。** 决策`SKIP_STRONG_INTERACTION_GATE_FAILED`。不消耗新100+100
holdout，不追加替代特征/方向/阈值搜索。唯一固定结构候选是retained root-neighbor
packets在给定retiming下的lower event-ID SET fanout，非零仅Wiki0/100、Reddit8/100；
它也不具备每组至少20低/高case的variation条件。这不是所有lower packets均不变的结论。

58/58回归检查通过，新增强制gate跨depth一致、严格visibility、no-backfill、自然diagonal
masked等价、finite-pool oracle与factorial恒等式等检查。两阶段×两数据集各2个smoke，
共8个完整重复。Gate baseline/native diagonal masked误差均0；exact recomposition最大
3.34e−6/2.86e−6。Oracle原锁定选择重复误差≤1.91e−6，选定例native重建≤2.86e−6，
joint-null≤1.91e−6。独立脚本重算全部raw vectors、bootstrap、固定gates、每个oracle
candidate/event、匹配calipers、source/asset/archive hashes和锁定顺序；内部审计PASS。

四个单线程CPU任务均COMPLETED：26350 Wiki gate5:08，26351 Reddit gate5:56，
26352 Wiki oracle7:35，26353 Reddit oracle10:01；峰值约.85/2.02/.94/2.27GiB，
无失败科学运行、训练、vendor变更或TGN实验。后处理用显式NumPy scalar JSON serializer
写出冻结汇总，不更改任何数值定义或bounds；完整命令见postprocess.sh。

详见[四格对照与oracle报告](explore_outputs/tgnn_mechanism_discovery/TGAT_GATE_CLOCK_REPORT.md)、
[冻结协议](explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_GATE_CLOCK.md)、
[主分析](explore_outputs/tgnn_mechanism_discovery/results/tgat_gate_clock_analysis.json)、
[oracle分析](explore_outputs/tgnn_mechanism_discovery/results/tgat_reversal_oracle_analysis.json)、
[独立审计](explore_outputs/tgnn_mechanism_discovery/results/tgat_gate_clock_audit.json)。

## 25. Exact physical-history cancellation与新queries验证（2026-10-15）

第24节否定强时间特有效应后，研究者要求新的候选claim，并批准检验：同一历史事件B经
不同lower-history packets进入模型时，路径作用能否互相抵消；阻断一组路径反而能使B的
完整删除效应变大；固定时间的邻居替换能否改变这种抵消。该新假设不救援temporal-specific
路线，也未声明新原理、已验证新颖性或跨TGNN泛化。

先在第24节的旧100+100 queries上冻结并运行exact干预；沿用跨8格保留且排除A/X的
targeted面板2331/2189。每例只比较outside时间的旧gate与forced新gate。所有route干预
只改变删除B时的状态，单个context内unmasked logit保持完全相同；不同context的baseline
可变化。Deletion都是no-backfill。直接顶层B mask在所有干预中一致。

第一层粒度为R/K/V：完整root-state（含Q/residual/merger）、neighbor Key、neighbor Value，
全部8个子集用exact trained model求值。K/V共享同一个lower representation，其对立本身
不能证明物理history复用抵消。第二层粒度为physical packet：每个包含B的root或neighbor
一层packet只计一次，排除直接被top mask掉的B自己的neighbor slot。

每个B先从稳定packet（root或两gate都保留且非A/X的neighbor）中，按局部删除状态差的
L2 norm选一个p，ties按group/row；此时不计算top masked score/梯度/route outcomes。
锁定该p，再比较仅p变化、除p外全变化、全部变化。Neighbor packet的K和V始终一起变，
root packet变完整root route；没有按结果搜索更好的p。

记d0为冻结lower状态的top-only deletion，dp/dc/da分别为p、其补集、全部变化下的完整
deletion effect；ep=dp−d0、ec=dc−d0、ea=da−d0。Qualified physical cancellation要求：
至少2个物理packet；ep/ec异号且绝对值均≥.01；max(|ep|,|ec|)−|ea|≥.01；以及
max(|dp|,|dc|)−|da|≥.01。因此既要间接抵消，也必须使**完整**事件作用在阻断一路后更大。
不是仅找异号gradient项，也不把signed变化与absolute importance混用。

| 旧100例 | Eligible event–query读数 | Qualified | Queries至少1个 | Query-weighted合格率[95% CI] |
|---|---:|---:|---:|---:|
| Wiki | 1907 | 425 | 94/100 | 22.6% [19.9,25.5] |
| Reddit | 955 | 248 | 76/100 | 25.5% [21.0,30.3] |

预定existence gate（每组≥10 queries）与更强prevalence descriptor（≥30 queries、
eligible query-weighted rate≥20%、区间下界>10%）都通过。固定时间换邻居后，旧/新
qualified状态改变且recursive blocking-gain变化≥.01的queries为80/100、52/100；
modulation gate（≥10 queries）均通过。两个half的score有足够variation，按原计划进入
新query验证。

唯一When候选为surrounding-history Jaccard overlap，排除B自身；p vs其他每个physical
packet取平均，方向事先固定为正。用旧200例拟合两个case-weighted logistic诊断模型，
baseline为log路径数、pair过去交互频率、p/其补集的归一化local-state-change budgets；
另一个只加overlap。参数固定L2=.01、2000步、step=.1、旧数据standardization，无调参。
这是小型诊断拟合，不是TGAT训练或新explainer。拟合overlap系数−.1292，先于任何新
outcomes已知，因此正向条件的该gate分量已不成立；仍按预定阶段独立复现causal现象并
测冻结predictors，不翻score方向或换属性救援。

新100+100按原structure-only SHA256顺序选择，排除全部旧selection与继承排除记录：
Wiki418contexts/449targets，Reddit300/300。两数据集所有features、p、scores、classifier
predictions和旧median阈值先于任何新route outcomes全局锁定。所有cases保留，Wiki1例、
Reddit4例无eligible共享packet，也未换样。新targeted panels共2247/2249，per-query范围
9–36/15–35；同checkpoint/test时间段允许共享其他历史事件/端点。

| 新100例 | Eligible读数 | Qualified | Queries至少1个 | Query-weighted合格率[95% CI] | Context调制queries |
|---|---:|---:|---:|---:|---:|
| Wiki | 1826 | 471 | 95/100 | 26.6% [23.5,29.7] | 70/100 |
| Reddit | 1147 | 283 | 76/100 | 24.0% [20.0,28.1] | 57/100 |

新两组existence、prevalence和modulation gates均通过。合格比例指eligible event–query
readouts，不是所有历史事件prevalence或因果贡献占比；置信区间按query重采样10000次。
新集release/onset readout pairs为100/94与66/68，同query可含多个事件。

一个按固定query/event顺序取到的Reddit新例：query603230，B465737，p=`0/event:466203`。
d0=.08580，dp=.12708，dc=.03895，da=.07939；ep=+.04128、ec=−.04686，两路对立。
保留p的删除变化、阻断其补集变化后，完整作用从.07939升至.12708，gain=.04769。
这是结果后的说明例，不是预测成功案例；对每个新qualifying query的第一个positive额外
做native hook重验，共95/76queries，最大误差均≤1.91e−6，不改任何主label/threshold。

**预定When条件失败。** 正向overlap AUROC=.43784 [.39971,.47485] /
.46619 [.41812,.50984]，低于预设.65。Controls+overlap Brier改善.000380
[−.000756,.001531] / .000168 [−.001767,.002129]，两边区间跨零。Low/high组的
query-weighted cancellation为30.6%/19.5%、28.5%/17.4%；不将观察到的反方向当作
预注册成功。实际新分组始终用旧阈值.4892258/.4625；nested exact-summary helper中的
`overlap_development_median`只是当前set描述性median，未用于prediction或grouping。

约additive的physical positives（|J|≤25%孤立路径effect预算，J=ea−ep−ec）为437/471、
273/283；nonlinear剩余保留，非另一个主gate。Single-physical-path读数中的projection
cancellation也有4/421、12/1101，不将physical单路径零发生率当成reuse独特因果证据。
本轮是明确的条件计算干预：hybrid可off-manifold，不证明自然可达图修改、唯一必要性，
也未排除一般非线性aggregation/attention机制或已有interference原理。

64项development检查、67项new-query前检查、8个smoke完整重复，所有数值bounds保持。
新unmasked/frozen identity误差0；full native endpoint误差≤3.82e−6，native route clamps
≤1.91e−6。独立脚本核对physical packet/selection、CSV pair频率、route算术、fixed gates、
classifier2000步拟合、所有新predictions、rank-statistic AUC/query-bootstrap、Brier、source/
asset/archive hashes与全局锁序；两个audit均PASS。四jobs26354–26357 COMPLETED，
2:44/3:01/7:18/7:46，单线程、峰值≤2.12GiB，未有失败科学运行、TGAT训练或vendor改动。

可辩护claim为：**在这些TGAT设置中，同一历史事件经多个physical history packets传递的
删除变化可相互抑制；阻断一路可使完整删除效应变大，采样context变化可调制这一抵消。**
这支持明确的计算How及新query复现；简单When、cross-architecture泛化与研究新颖性仍
未建立，不重新宣称第24节已失败的强时间特有机制。

详见[Exact cancellation报告](explore_outputs/tgnn_mechanism_discovery/TGAT_EXACT_CANCELLATION_REPORT.md)、
[冻结协议](explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_EXACT_CANCELLATION.md)、
[新案例全局预测锁](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_condition_lock.json)、
[新案例分析](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_condition_analysis.json)、
[独立审计](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_condition_audit.json)。


## 26. 顶层 attention / Value / root bypass：完整通道拆分（2026-10-15）

用户授权完成“正常、固定attention、固定内容”实验。模型包含root residual和merger直连，
因此拆为W/V/R三通道全部8格：W=top Query/Key计算的attention分布；V=neighbor投影
Value内容；R=root进入attention residual及merger。Root进入Query归W，不能与R混算。
Bits W1/V2/R4；full7、fixed-attention6、attention-only1、value-only2、root-only4。

只控制顶层如何消费lower history；底层attention在删除B时仍原样重算。冻结分布取direct-only
删除参考（top删除B、lower不变），不是含B的unmasked weights；direct mask/renormalization
在所有arms一致。每个context内unmasked prediction完全相同，all-zero=d0，all-on=原模型。
Physical p由局部delta norm事前选定，保持上一轮稳定p、retained面板及no-backfill定义。

Development复用上一轮condition的100+100已知full-label queries，明确不是独立复现。
本轮replication另从同SHA256排序/同时间段选100+100，排除全部旧context/target及继承
排除。所有数据集/两set先全局锁定样本、源代码、协议和assets，再出任何channel outcomes。
Wiki排除518contexts/549targets，Reddit400/400。新面板2264/2162，eligible1815/958。

| 新100例 | 通道 | Qualified/eligible | 有抵消queries | Query-weighted rate [95% CI] | 原full positives的保留率 [95% CI] |
|---|---|---:|---:|---|---|
| wikipedia | full | 434/1815 | 93/100 | 22.8% [20.4,25.3] | 100.0% [100.0,100.0] |
| wikipedia | fixed_attention | 424/1815 | 93/100 | 22.5% [19.8,25.3] | 68.2% [61.8,74.2] |
| wikipedia | attention_only | 214/1815 | 84/100 | 12.9% [10.8,15.0] | 23.0% [17.5,28.7] |
| wikipedia | value_only | 252/1815 | 76/100 | 13.0% [10.7,15.4] | 32.8% [26.9,38.7] |
| wikipedia | root_only | 28/1815 | 27/100 | 1.5% [1.0,2.0] | 4.8% [2.6,7.6] |
| reddit | full | 262/958 | 76/100 | 28.1% [23.4,33.2] | 100.0% [100.0,100.0] |
| reddit | fixed_attention | 251/958 | 63/100 | 24.5% [19.6,29.6] | 62.3% [53.8,70.9] |
| reddit | attention_only | 118/958 | 53/100 | 13.0% [9.5,16.9] | 15.4% [9.8,21.5] |
| reddit | value_only | 73/958 | 33/100 | 4.6% [3.1,6.3] | 12.6% [7.9,17.9] |
| reddit | root_only | 22/958 | 20/100 | 1.3% [0.8,1.9] | 3.0% [1.5,4.7] |

保留率分母是每query原full-qualified读数，先query内平均再跨有positive的queries平均，
不是模型因果贡献比例；rate以每query eligible读数为分母。原full-positive某arm仍qualified
并不证明各路径数值或符号完全不变，更不证明某通道是唯一自然机制。
预设existence gates（每dataset/set>=10queries）：attention_only=True, fixed_attention=True, root_only=True, value_only=True。
Substantial fixed-attention retention gate（>=30full-positive queries、mean>=50%、下界>30%）
跨两数据集/旧新两sets：True。
固定attention保留率是否稳定高于attention-only（所有paired95%下界>0）：
True。

保存所有8cells的dp/dc/da、间接ep/ec/ea、physical interaction J和WVR factorial单项/
二阶/三阶有限差分。Value+root组合合格、两个单项均不合格，不自动等于大非线性交互。
Fixed-clock旧/forced新context调制与另一个context的rate另列，未追加结果后成功门槛。

71项回归测试通过。全部事件/context full deletion对native no-backfill重验；development
还与上一轮physical和native记录对照。每query/context固定first3事件的p/c/all、全部8格
用native模块hooks独立重验；smoke2完整重复。独立audit检查source/assets/archive、
全部raw代数/label/focal、选样完整顺序、query-bootstrap/paired区间及固定gates。
无TGAT训练、classifier拟合、TGN实验或vendor改动。内部hybrid可off-manifold；不证明
全部softmax均无关、TGAT特有、跨架构泛化或研究新颖性。When预测问题仍未解决。

见[通道拆分报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_CHANNELS_REPORT.md)、
[协议](explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_CANCELLATION_CHANNELS.md)、
[分析](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_channels_analysis.json)、
[审计](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_channels_audit.json)。


## 27. 抵消是否依赖动态归一化和ReLU门控？（2026-10-15）

用户要求把三个未测操作“都运行”。原模型不改，新增独立模块
`sampling_cliff.cancellation_nonlinearity`。L固定顶层两个endpoint的LayerNorm均值/方差，
M固定两个top root-merger的ReLU masks，D固定最终affinity/readout ReLU mask；
L1/M2/D4全部8组合，交叉正常及固定顶层attention，共16个cells，逐p/c/all评估。
Lower attention/非线性仍正常重算；fixed-attention+LMD才可从physical变化一路到logit
形成精确仿射关系。正常attention+LMD的上游softmax/Value乘积仍可产生physical J。

沿用第26节全部development/replication cases（各dataset各100，总400），以及相同B
面板/稳定p/补集/no-backfill、同outside时间旧/forced新context。两个cohorts的旧完整及
通道labels都已知，因此只是既有sets上的新intervention结果，不称本轮新样本预测复现。
新clamp outcomes前全局冻结源代码、测试、协议、assets和旧inputs，无结果后换样/换p。

共同anchor是direct-only删除（top mask B、lower状态冻结）。冻结LN用native输出加
(z-z0)*gamma/sqrt(var0+eps)，保持anchor浮点值精确；ReLU按anchor开关乘当前input，
不是冻结输出，所以开门units在counterfactual中可以传负值。所有cells保持native factual
logit及共同d0；这是删除条件下的hybrid，不是一整个全局线性训练模型或自然可达历史。

| 既有replication集 | Attention | 固定操作 | 合格/eligible | 有抵消queries | 对该attention native-downstream的同方向保留率 | 对原完整TGAT的同方向保留率（描述性） |
|---|---|---|---:|---:|---|---|
| wikipedia | dynamic_attention | freeze_ln | 437/1815 | 94 | 83.8% [78.5,88.6] | 83.8% [78.5,88.6] |
| wikipedia | dynamic_attention | freeze_merger_relu | 429/1815 | 92 | 92.7% [88.8,96.0] | 92.7% [88.8,96.0] |
| wikipedia | dynamic_attention | freeze_decoder_relu | 485/1815 | 92 | 94.0% [90.8,96.7] | 94.0% [90.8,96.7] |
| wikipedia | dynamic_attention | freeze_all | 478/1815 | 93 | 82.0% [76.5,87.1] | 82.0% [76.5,87.1] |
| wikipedia | fixed_attention | freeze_ln | 421/1815 | 92 | 87.1% [82.4,91.4] | 66.5% [60.0,72.7] |
| wikipedia | fixed_attention | freeze_merger_relu | 413/1815 | 93 | 93.8% [90.9,96.3] | 66.6% [60.3,72.6] |
| wikipedia | fixed_attention | freeze_decoder_relu | 478/1815 | 93 | 94.3% [91.7,96.6] | 70.8% [64.3,76.9] |
| wikipedia | fixed_attention | freeze_all | 461/1815 | 94 | 85.6% [80.9,89.9] | 66.6% [60.1,72.8] |
| reddit | dynamic_attention | freeze_ln | 258/958 | 72 | 76.8% [68.4,84.6] | 76.8% [68.4,84.6] |
| reddit | dynamic_attention | freeze_merger_relu | 263/958 | 76 | 94.3% [89.9,97.8] | 94.3% [89.9,97.8] |
| reddit | dynamic_attention | freeze_decoder_relu | 271/958 | 75 | 90.3% [83.9,95.5] | 90.3% [83.9,95.5] |
| reddit | dynamic_attention | freeze_all | 278/958 | 73 | 81.4% [73.9,88.2] | 81.4% [73.9,88.2] |
| reddit | fixed_attention | freeze_ln | 252/958 | 64 | 86.5% [80.1,92.2] | 58.4% [49.5,67.2] |
| reddit | fixed_attention | freeze_merger_relu | 253/958 | 65 | 96.8% [94.4,98.8] | 65.1% [56.6,73.5] |
| reddit | fixed_attention | freeze_decoder_relu | 260/958 | 65 | 94.3% [89.9,97.8] | 61.4% [52.9,69.6] |
| reddit | fixed_attention | freeze_all | 264/958 | 65 | 85.5% [79.4,91.0] | 58.2% [49.4,66.8] |

沿用的两个blocking-gain条件分别取max：间接gain和完整效应gain的最优阻断组可以不同。
本轮不额外声称同一阻断同时达到两种gain，也没有在结果后修改该资格定义。

Oriented retention先在每query的该attention-mode native-downstream positives内计算，
再跨有positive的queries平均；要求qualified且p/c符号方向保留。Created positives、
仅标签保留、对原full-model positives保留率和all-eligible rate均单列，不混分母/因果份额。
预定gates跨两数据集/两sets：dynamic_attention: 全固定substantial gate=True, 单独固定层的required gates={'freeze_ln': False, 'freeze_merger_relu': False, 'freeze_decoder_relu': False}；fixed_attention: 全固定substantial gate=True, 单独固定层的required gates={'freeze_ln': False, 'freeze_merger_relu': False, 'freeze_decoder_relu': False}。
Single-clamp required gate只指该条件干预下retention<=50%且95%上界<70%，不能把某些
readouts消失推成该层在原自然计算中“首次创造了反向作用”。

全部固定后，系数g由仿射surrogate推导，ep=g·(x0-xp)、ec=g·(x0-xc)，x拼接两个
endpoint的pre-LN和root-merger输入。它不是原LayerNorm动态统计的自然Jacobian，
也不是之前局部预测成功率。固定attention后物理boundary delta可加，J应在浮点误差内为0。
全部raw readouts均校验此identity。独立脚本不调用新replay/gradient函数，使用native
捕获的masks、原权重矩阵逐层解析推导g，检验首2query/每set/dataset/两个context全部
B：772个readout/mode，最大投影误差
2.32e-06 logit。支持的是明确的条件计算解释，不证明
为何训练得到该读出方向，也未找到raw-history发生条件或恢复temporal-specific claim。

75项回归检查全部通过；pre-lock曾因测试中不存在的torch.flatnonzero API失败，改为
已有torch.nonzero后全量重跑，原失败日志保留，科学outcomes前修正。所有原native cells
与第26节逐事件p/c/all重现；完整删除对native no-backfill逐事件检验。每query/context
first3 events、p/c/all、全部16 cells运行native hooks独立验证。Smoke2完整重复，原bound
不放宽；raw代数/qualified/orientation/query-bootstrap/gates/source/archive审计均PASS。
四个单线程CPU jobs26364–26367；无训练、vendor改动、TGN实验或classifier拟合。

见[下游非线性报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_NONLINEARITY_REPORT.md)、
[冻结协议](explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_CANCELLATION_NONLINEARITY.md)、
[结果](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_nonlinearity_analysis.json)、
[解析系数审计](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_nonlinearity_affine_audit.json)。


## 28. 是历史变化方向不同，还是不同路径读法不同？（2026-10-15）

按研究者授权做2×2norm-preserving干预，固定top attention/LayerNorm统计量/merger及
prediction ReLU masks（第27节已验证的affine surrogate）。旧400 queries、相同B/p/
补集/retained面板、no-backfill和fixed-clock两context均保留，无新cohort或训练。

关键改进是在共同的一层TGAT编码器输出空间中，明确每个physical packet的delta_j与
有效读出a_j，e_j=a_j·delta_j；不把root/pre-LN两种不等坐标直接混着做方向比较。
Root的a来自raw-query residual首d维加merger-root，neighbor的a来自固定head attention、
output及Value投影；source/destination均包括。Keys在固定attention下无导数。

四cell为actual、只统一delta方向、只统一a方向、同时统一。每条向量的L2 norm不变，
零向量保持零。主要公共方向来自既有locked focal p，所以p的标量效应在四cell完全
不变。一个事前备用来源为旧context中在新context也存在的最大local-change nonfocal
packet，ties group/row；不按结果换来源。两者都统一后没有异号是数学必然，只是sanity。

读出方向干预作用于effective affine coefficient，不伪装成修改一个全局共享decoder。
Native验证用等价Householder activation旋转实现Q^T a=统一后的a，保存原始模型参数；
数学factorization保持原delta，等价native实现会旋转activation，二者区别已披露。
这仍是内部hybrid，可off-manifold，不证明自然历史变更、原网络唯一机制或训练原因。

| 既有replication集 | 公共方向来源 | Cell | Qualified/defined eligible | 原affine positives同方向资格保留 | 异号保留（无幅度阈值） |
|---|---|---|---:|---|---|
| wikipedia | focal | actual | 461/1815 | 100.0% [100.0,100.0] | 100.0% [100.0,100.0] |
| wikipedia | focal | same_history_direction | 455/1815 | 58.9% [51.9,65.9] | 64.0% [57.1,70.7] |
| wikipedia | focal | same_readout_direction | 213/1815 | 28.5% [22.3,35.2] | 32.6% [26.1,39.3] |
| wikipedia | focal | both_same | 0/1815 | 0.0% [0.0,0.0] | 0.0% [0.0,0.0] |
| wikipedia | alternate | actual | 455/1617 | 100.0% [100.0,100.0] | 100.0% [100.0,100.0] |
| wikipedia | alternate | same_history_direction | 438/1617 | 54.4% [48.0,60.9] | 62.6% [55.9,69.2] |
| wikipedia | alternate | same_readout_direction | 228/1617 | 24.6% [18.1,31.5] | 31.8% [25.4,38.6] |
| wikipedia | alternate | both_same | 0/1617 | 0.0% [0.0,0.0] | 0.0% [0.0,0.0] |
| reddit | focal | actual | 264/958 | 100.0% [100.0,100.0] | 100.0% [100.0,100.0] |
| reddit | focal | same_history_direction | 256/958 | 58.5% [49.2,67.8] | 63.3% [53.7,72.5] |
| reddit | focal | same_readout_direction | 123/958 | 36.3% [27.0,46.1] | 43.4% [33.9,53.4] |
| reddit | focal | both_same | 0/958 | 0.0% [0.0,0.0] | 0.0% [0.0,0.0] |
| reddit | alternate | actual | 254/857 | 100.0% [100.0,100.0] | 100.0% [100.0,100.0] |
| reddit | alternate | same_history_direction | 237/857 | 50.0% [40.6,59.1] | 55.9% [46.3,65.4] |
| reddit | alternate | same_readout_direction | 116/857 | 29.5% [20.6,38.9] | 31.9% [22.6,41.8] |
| reddit | alternate | both_same | 0/857 | 0.0% [0.0,0.0] | 0.0% [0.0,0.0] |

资格和p/c符号均保留才算oriented retention；分母是该affine actual positives，先query内
平均再跨positive queries平均，不是原完整nonlinear model positives或因果贡献份额。
额外保留不带.01阈值的异号、meaningful opposition、normalized cancellation C、预算比例、
created positives和未定义来源。旧两个blocking gains各自取max，不假定同组阻断最优。

主来源下，Wiki/Reddit既有replication异号保留为统一历史64.0%/63.3%、统一读出
32.6%/43.4%，说明区别不只是跨过资格阈值。对应scalar预算readout median ratio约
.998/.972和1.228/1.006；固定向量norm不等于固定投影，个案幅度变化仍须保留。
主/备用来源、两数据集、两sets，统一历史减统一读出的paired retention差区间均>0；
但备用方向改变具体比例（有的统一历史mean<50%），不声称与来源无关的多数定律。

预设primary gates：
- heterogeneous_readouts_alone_exist: True
- heterogeneous_histories_alone_exist: True
- strong_readout_only_persistence: True
- strong_history_only_persistence: False
- history_direction_dependence_under_focal_intervention: False
- readout_direction_dependence_under_focal_intervention: True
- both_uniform_algebraic_sanity: True

因此支持的解释是：**不同路径的有效读出方向差异，可以让同方向的历史变化产生正负
相反作用；历史方向差异也能单独维持一部分。** 统一读出方向会使更多既有对抗消失，
但不能称其每例唯一必要原因或把保留率当贡献占比。训练为何学到这些方向、raw-history
何时触发、TGAT/temporal特有性均未建立，原overlap/强时间机制失败保持。

主来源old-context物理eligible读数无undefined。备用来源Wiki dev/rep缺99/198读数、
2/6个affine positives；Reddit缺170/101读数、8/10 positives。逐组分母披露，不换样。
所有向量保存压缩NPZ（全53392组a/delta），每条有explicit vector_index和SHA256。
81项回归检查、4组smoke2病例及向量前缀精确重复；全事件actual p/c/all/d0匹配第27节。
First3/readout/context、两方向来源、全部4cell、p/c/all经native hooks独立验证。
原模型shared-hidden输入的独立autograd核对386读数、
1418路径，最大a误差8.91e-08，
历史delta误差0；全向量重算、资格/方向/来源选择、bootstrap/gates/provenance audit PASS。

审计工程修正单独保留：最初误要求JSON字符串迭代顺序等于numeric vector顺序，改为
explicit indices唯一且完整覆盖；系数audit的NPZ反复解压缓存化后重跑。不改任何科学
源码、向量、选择、labels或bounds。四CPU jobs26368–26371均COMPLETED，2:34–2:35，
单线程，峰值<=2.21GiB。无失败科学运行、训练、vendor改动或TGN实验。

见[方向拆分报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_GEOMETRY_REPORT.md)、
[冻结协议](explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_CANCELLATION_GEOMETRY.md)、
[分析](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_geometry_analysis.json)、
[全向量审计](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_geometry_audit.json)、
[独立系数核对](explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_geometry_coefficient_audit.json)。

## 29. 目前我们知道了什么：通俗总结（2026-10-15）

**目前最稳妥的结论：在我们测试的 TGAT 中，同一历史事件经不同中间表示传播时，可以产生相反且相互抵消的预测作用；路径读出方式的差异，是这种抵消的重要来源。采样改变后，这种平衡也可能改变。**

本节整理已有结果，不新增实验或修改此前的指标、资格定义和结论。

### 29.1 现象：改变采样，会改变模型如何依赖其他历史

一条事件跨过 Recent-K 的采样边界后，变化不只发生在它自己身上。
其他仍被保留的事件，对预测的影响也可能改变。这就是最初观察到的“历史依赖重组”。
等幅时间 control、no-backfill 和排除边界事件后的保留事件读数，支持这一现象。
但固定时间的普通邻居替换也几乎复现了 crossing 的变化，因此尚不能把它归为
Recent-K 边界与时间计算共同产生的独有效应（见第 24 节及四格对照报告）。

### 29.2 抵消：整体影响较小，也可能是不同路径互相削弱

“不同历史路径”指同一事件 B 被模型多处使用，例如同时进入当前节点和邻居的历史表示。
删除 B 后，这些中间表示都会变化，但经各自路径映射到最终预测时，作用方向可能相反。

以下是 Reddit 的一个实际受控案例（query 624789，B 501392），数值来自固定顶层
attention、LayerNorm 统计量及下游 ReLU 开关后的仿射对照，**不是原完整模型的总删除效应**：

| 间接作用 | 数值（logit） |
|---|---:|
| 经焦点历史表示传播 | −0.015861 |
| 经其他历史表示传播，合计 | +0.036046 |
| 两组汇合后的间接作用 | +0.020185 |

整体影响较小，不代表每条路径的影响都小，也可能是较大的相反作用互相削弱。
这里的正负指删除效应中的间接作用方向，不是说历史信息本身天然为正或负。
抵消可以是部分抵消，不要求总作用等于零；在完整非线性模型中，两组作用还可能有交互项。
我们已在 Wikipedia、Reddit 的另一批查询中复现合格抵消，但没有证明抵消解释了全部采样重组。

### 29.3 How：固定的路径映射本身，就足以产生相反作用

固定顶层 attention 权重，以及下游归一化统计量和激活开关后，很多抵消仍然存在。
因此，在这些受控条件下，不需要顶层 attention 每次重新分配或下游非线性切换，
固定的路径映射就足以让不同历史变化产生相反作用。底层历史计算仍正常重算。

### 29.4 计算层面的 Why：不同路径可以把同方向的历史变化读成“一推一拉”

最新实验在共同的一层历史表示空间中，分别统一“历史变化方向”和“有效读出方向”，
保留每条向量各自的长度。这里的“读法”是从某个中间表示到最终分数的有效路径映射，
不是仅指一个共享 decoder 参数矩阵。

| 干预 | Wikipedia 抵消同方向保留率 | Reddit 抵消同方向保留率 |
|---|---:|---:|
| 统一历史变化方向，保留不同读法 | 58.9% | 58.5% |
| 统一读法，保留不同历史变化方向 | 28.5% | 36.3% |

分母为既有 replication cohort 中原仿射对照的合格抵消读数；先在每个 query 内计算比例，
再跨有合格读数的 queries 平均。保留要求资格及两组符号方向均保留，**不是机制贡献比例**，
也不是全部事件中的发生率。本轮沿用此前 400 queries，没有新增独立样本。

结果支持：不同路径的读法差异，是抵消的重要来源；即使历史沿同一方向变化，
不同路径仍能给出相反作用。历史变化方向的差异也能单独维持一部分抵消。
去掉幅度资格阈值后，异号指标仍支持这个比较；换用事前备用公共方向，排序一致但比例变化。
所以不能把读出差异称为每个案例唯一必要的原因。两种方向同时统一后的零抵消是数学必然，
只作检查，不作为新机制发现。向量长度不变也不等于投影到分数后的幅度不变。

### 29.5 还没回答什么

| 问题 | 当前进度 |
|---|---|
| What：发生了什么？ | 已观察并复现采样后的历史依赖重组，以及复用历史路径之间的抵消。 |
| How：怎样产生？ | 已定位到多条历史表示路径的相反作用；固定顶层 attention 和下游状态后仍可产生。 |
| Why：为什么会有相反作用？ | 对训练好的模型，读出方向差异可以解释一部分；第34节配对早期重训练已检验任务监督作用，完整训练起源与适用范围依该节门槛判断。 |
| When：哪些未见历史会发生强抵消？ | 第33节历史变化对齐的完整非线性activation干预成立，但完整前瞻预测门槛仍失败；此前重叠、均衡度完整门槛失败保留。message contrast预测重组强弱，与抵消条件分开。 |
| 泛化与独特性 | 当前抵消机制证据限于所测 TGAT 的两个数据集/checkpoints；未建立跨架构规律、时间机制独特性或文献新颖性。 |

上述机制干预是内部受控混合状态，不保证能由自然历史变更实现。
下一层未解决的解释，是训练如何形成相反读出，以及如何在未见历史上预判强抵消；
不能把这些待验证问题写成已有结论。

证据见[精确抵消报告](explore_outputs/tgnn_mechanism_discovery/TGAT_EXACT_CANCELLATION_REPORT.md)、
[顶层通道拆分报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_CHANNELS_REPORT.md)、
[下游非线性报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_NONLINEARITY_REPORT.md)、
[历史方向与读出方向报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_GEOMETRY_REPORT.md)
及[四格对照报告](explore_outputs/tgnn_mechanism_discovery/TGAT_GATE_CLOCK_REPORT.md)。

## 30. When：跨预测端点的历史复用均衡度（2026-10-15）

按用户“进行下一步”的授权，优先检验一个新的When候选：同一历史事件在目标两端
physical packets中的复用越均衡，越容易强抵消。只选一个固定正向分数
2min(n0,n1)/(n0+n1)，固定high>=.5；不使用完整删除结果、梯度或带符号路径读出作为特征。
沿用原非线性TGAT、原qualified定义、focal路径及四个对照，旧100+100拟合两个小型
logistic诊断，随后锁定新100+100 contexts的全部特征和预测再测结果。

**结果：未通过两数据集预定条件门槛。** Wiki/Reddit原始正向score AUROC分别为
0.6701 [0.6348, 0.7028] /
0.6403 [0.5979, 0.6779]；加入balance的Brier改善为
0.0082 [0.0044, 0.0120] / 0.0069 [0.0004, 0.0138]。
开发集标准化balance系数0.409902，所有规则先于新结果锁定，无反转分数或换属性救援。
两边都有正向区分信号且在固定对照之外改善Brier；唯一未达项是Reddit原始score
AUROC=.6403<.65。它是初步预测候选，尚未达到预定的两数据集可靠性门槛。

原抵消机制在新queries中有91/100、
79/100出现；这与When条件门槛分开判断。
Score本身是采样路径结构属性，但focal选择和预算对照使用局部一层删除，因此完整流程
仍是model-assisted；关联不等于因果条件，更不解释训练起源或证明TGNN特有性/新颖性。
此前overlap失败保持。84项检查、全部新query原生membership重建、独立拟合及统计审计通过。

报告：[跨端点复用条件实验](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_BALANCE_REPORT.md)。

## 31. When因果条件：真实事件采样替换的可行性审计（2026-10-15）

按用户授权推进跨端点复用均衡度的受控检验。复用上一轮各100个queries，同一B和语义
focal p，两端各换一个真实可见历史事件，总physical路径数固定。Treatment跨过balance=.5，
变化>=.25；control维持两端路径计数。五个变化幅度量同时匹配<=2%，每个事件最多32个
treatment和32个control候选；池为两端各20个窗口外近期可见事件。未使用原有或新路径
抵消结果、梯度符号或有符号读出挑选配对。

**结果：未通过配对覆盖门槛，未运行效应检验。** Wiki/Reddit分别有34/100、
14/100 queries具备结构候选，但只有11/100、
5/100同时满足全部匹配条件；预定要求两边均>=30。
这表示该有界对照设计的可比性覆盖不足，不是balance无因果作用或原抵消机制不成立的证据。
未放宽calipers、扩候选池或用synthetic activation路由替代原始membership属性。

这是强制top sampler membership的实验，成员来自真实可见历史，底层原生重算；不能称为
未修改recent-K下的自然历史因果效应。之前When预测的正向信号及完整gate失败结论保持。
89项检查和独立结构/匹配算术/原生joint descriptor抽查通过，两个CPU准备任务完成。

报告：[均衡度受控干预可行性](explore_outputs/tgnn_mechanism_discovery/TGAT_BALANCE_INTERVENTION_REPORT.md)。

## 32. When受控子群：均衡度主效应失败，读出方向依赖通过（2026-10-15）

保留第31节的全部候选池、排序、两端真实可见事件替换及五项2%匹配规则，在尚未使用的
context/target上做前瞻招募；这次明确估计可干预子群，不能挽救上一轮无条件覆盖失败。
Wiki筛查390个可用contexts，招募31组；Reddit按预定上限筛查1500个，招募46组。
完整排除清单、SHA顺序、筛查及拒绝记录保留，所有配对先于新效应全局锁定。

**完整非线性主效应失败。** 按balance变化方向定向的qualified_T-qualified_C：
Wiki=0.1290 [0.0000, 0.2903]，Reddit=-0.0652 [-0.2174, 0.0870]。
没有改变分数方向、标签、calipers或事后挑选子群。不能据此宣称均衡度可可靠控制强抵消。

**独立预定的条件仿射读出检验通过两数据集门槛。** 固定同一旧focal读出方向作为所有
packet/old/T/C的共同方向，保留各系数范数及历史变化向量。实际定向endpoint cancellation
C增量分别为0.2218/0.2874，统一读出后为0.0791/0.0518；配对下降
0.1428 [0.0221, 0.2596] / 0.2356 [0.1297, 0.3397]。
它支持该子群中均衡度与抵消的仿射关系依赖读出方向差异，不能替代失败的非线性主效应，
也没有解释训练为什么形成相反读出。

92项回归检查、全量筛查与匹配算术审计、178次原生joint descriptor核查及效应/统计审计
通过。四个CPU任务完成；原权重与vendor不变，旧失败证据逐文件校验保留。

报告：[前瞻招募受控子群](explore_outputs/tgnn_mechanism_discovery/TGAT_BALANCE_SUPPORT_REPORT.md)。

## 33. When计算条件：跨端点变化对齐的非线性干预通过，前瞻预测仍失败（2026-10-15）

**新得到的正证据：固定各路径变化量级后，改变两端历史变化的相对方向，能系统性改变
完整非线性TGAT中的强抵消率。** 这是受控activation计算条件，不是自然历史的可靠预测规律。

动机只来自旧开发数据：同端同类packet读出对的负cos率为0，两端同类为.987/.968。
据此预先固定一个正向分数S=2max(D0·D1,0)/(||D0||²+||D1||²)，D0/D1为两端
physical packets的一层局部B删除变化之和。它不用完整删除logit、路径效应、梯度或读出
系数，但需要局部一层删除计算，所以是model-assisted历史响应属性，不是纯图结构属性。

测试选第32节完整筛查记录中最先100个合格且未匹配的queries/数据集，旧开发集和招募
效应组之外，先锁定全部特征、预测和旋转事件，再计算任何完整新删除结果。原始输入曾被
无结果筛查，准确称为“已筛查、结果未见的未匹配子群”，不能称为完全未见输入或总体样本。

**前瞻预测完整gate失败。** Wiki/Reddit原始S AUROC为
.6875 [.6519,.7204] / .6395 [.5960,.6789]；超出原四项controls+旧count balance的
query均值Brier改善为.001706 [-.000037,.003425] / .000153 [-.001104,.001468]。
两边增量区间均含0，Reddit原始AUC还低于.65。保留正向关联与完整失败，不反转分数救援。

**独立预定的完整非线性旋转检验通过两数据集门槛。** 每query事先按局部范数potential
选一个B；保留focal所在端，另一端全部physical B删除变化向量做同一个正交Householder
变换，使两端sum同向(high)或反向(low)。保持每条packet范数、端内Gram矩阵、路径数、
事件membership、直接B mask和unmasked baseline；focal dp不变，完整顶层attention/decoder
原生重算并做native clamp回放。不是用仿射近似代替非线性结果。

| 数据集 | 两端非零、可定义的query | high强抵消 | low强抵消 | 配对增量及95% query bootstrap |
|---|---:|---:|---:|---:|
| Wikipedia | 67/100 | 26/67=38.8% | 8/67=11.9% | +26.9pp [14.9,38.8] |
| Reddit | 34/100 | 15/34=44.1% | 5/34=14.7% | +29.4pp [8.8,50.0] |

这是删除条件下的内部activation hybrid，不保证自然历史可达；结论限于上述已筛查未匹配
且两端sum非零子群、原TGAT两个checkpoints。不是每例必然抵消，不证明TGNN独有性、
文献原创性，也不解释训练为什么学出相反读出。固定query bootstrap为探索性描述，共享历史
依赖和反复候选探索的乐观风险仍在。原overlap/count balance/自然sampler主效应失败不变。

92项既有回归+4项专门检查通过，独立重提400个开发/测试query的特征、重拟合诊断、
重算标签和统计、原生重放101个可定义旋转case，smoke严格重复。原审计误将full-panel
batch用于single-event旋转回放，出现约1e-6浮点差异；保留原脚本和失败日志，修复回放
批次后审计通过，实验源/原结果/协议/容差/gates均未改。详见报告内审计修复记录。

报告：[历史变化对齐条件](explore_outputs/tgnn_mechanism_discovery/TGAT_HISTORY_COHERENCE_REPORT.md)。

## 34. Why主线：固定预算配对重训练与When边界（2026-10-15）

按用户授权，以Why为主线、When配套，两个数据集各3个种子，正常监督与batch内平衡
打乱监督配对训练。每arm固定1024次更新、bs512、Adam1e-4，记录0/1/8/64/256/1024。
监督两组共享初始化、全部训练输入/负样本、优化器和每步dropout随机状态；保存权重、
optimizer和RNG。原始训练完整日志/seed不存在，upstream脚本的n_degree未实际传入模型，
因此明确为K10的有界早期重训练，不能称原checkpoint训练轨迹复现或收敛起源解释。

全局锁定split/随机标签/输入序列/32个固定query-B-focal/代码资产后才运行。固定案例来自
已有development，仅按physical membership、端点计数及ID选择，同一组案例用于所有状态。
R为跨端点同role有效系数cos<0的query均值比例，使用固定attention+LMD条件读出；完整
非线性qualified与norm-preserving高/低方向干预另外评估。

**预定两数据集完整门槛：反向读出比例稳定增加=FAIL；相对初始化R增加>=.20=FAIL；完整非线性强抵消增加=PASS；最终方向干预=PASS。** 所有门槛分别保留，不用其他正结果挽救失败项。
三seed为训练重复单位；query不是额外独立训练。保存连续cosine、读出范数、全部时间点和
same-endpoint controls，完整qualified率对logit量级敏感。

| 数据集 | Seed | 初始R | 正常最终R | 打乱最终R | 最终validation AUC正常/打乱 | 最终qualified正常/打乱 | 正常最终high-low |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wikipedia | 101 | 0.775 | 1.000 | 0.003 | 0.961/0.469 | 0.375/0.000 | +0.156 |
| Wikipedia | 202 | 0.372 | 1.000 | 0.942 | 0.958/0.582 | 0.219/0.000 | +0.125 |
| Wikipedia | 303 | 0.965 | 1.000 | 0.978 | 0.960/0.558 | 0.344/0.000 | +0.312 |
| Reddit | 101 | 0.842 | 0.972 | 0.788 | 0.956/0.572 | 0.250/0.000 | +0.156 |
| Reddit | 202 | 0.402 | 0.969 | 0.985 | 0.961/0.592 | 0.344/0.000 | +0.125 |
| Reddit | 303 | 0.970 | 1.000 | 0.073 | 0.959/0.589 | 0.406/0.000 | +0.250 |

任务放大要求每seed正常最终validation AUC>=.75且比打乱>=.10，每seed正常最终R>=.70，
所有配对R差>0且均值>=.15，定义覆盖达标，两数据集均满足。附加初始化增量门槛要求每seed
R相对初始化增加>=.20。协议将此项称为task-created，但未要求初始R低，因而即使
该数值门槛通过也不能解释成由无到有；解释命名修正单独记录、原计算/协议/gates均不变。
完整强抵消要求每seed相对初始化及打乱均增加>=.10；When要求
每seed>=24个定义case且high-low>0、三seed均值>=.05。这些是固定内部探索门槛，
不是外部复现、唯一训练原因或文献新颖性证明。训练监督差异也不能识别哪类真实链路结构
具体负责，或证明某个参数block介导了变化。未达训练门槛时，早期时间预算和初始化
既存机制都是保留解释，不延长训练或挑seed补救。

92项回归+6项专门检查、全部72个检查点和全部角色/标签/统计审计、固定前两query的
独立原生效应及旋转重放通过。资源调整在任何新机制读数前单独记录：未启动的大MIG
任务改用较小同代H200 MIG，每对共享硬件，科学协议/输入/源文件/gates未改；保留被取消
的pending任务与实际资源日志。原始权重/vendor/旧失败结果逐文件保留。

报告：[早期训练来源实验](explore_outputs/tgnn_mechanism_discovery/TGAT_TRAINING_ORIGIN_REPORT.md)。

本轮可支持的Why结论是：这些固定案例在6/6随机初始化中就有合格强抵消，正常任务训练
进一步增强了其功能表现。三seed平均qualified率：Wiki7.29%→31.25%，Reddit7.29%→33.33%；
打乱监督最终均为0。两边每个seed都达到单独预定的功能增量门槛。反向读出比例的严格
放大门槛则失败：Reddit seed202正常R=.96875，小于打乱R=.98524。不能把功能增强解释成
方向比例必然增加，更不能宣称训练从无到有创造相反读出。读出夹角与系数范数一起变化，
仍需干预区分其各自贡献。最终方向干预在全部6个正常训练模型中为正，三seed均值
Wiki/Reddit为+19.79/+17.71个百分点；这是内部计算条件的额外支持，仍不解决自然历史预测。

## 35. 训练因素拆分：不能将功能增益主要归因于方向更相反

2026-10-15追加。用户要求仔细验证方向/幅度/历史表示的贡献。仅复用第34节18个
检查点：两数据集、seed101/202/303、初始化I/正常最终N/打乱最终S，不新增训练。
固定原来32个query/B/焦点packet，I→N和S→N分别检验。旧端点已看过，本轮只对新干预
输出提前冻结，不是未见案例的独立确认。旧比例/When失败不变。

条件层面在t_j=w_j·d_j中分开替换读出单位方向、逐packet范数、整条历史删除变化，
运行全部8组合，以全部替换顺序的Shapley均值记录贡献。方向依赖同seed隐藏坐标及
直接B屏蔽/attention/LN/ReLU条件状态，并不是独立模型参数。归一化C按固定p/补集计算，
不同于先前跨端点同role读出cosine；辅助强递归率保留.01幅度门槛但排除直接B效应，
不是完整模型qualified。所有seed方向均有定义，覆盖32/32。

完整非线性层面运行I/N/S历史表示接口×I/N/S上层模块全部9组合。接口供体提供隐藏表示、
顶层时间/边特征、padding及局部B删除变化；受体提供attention/LN/merger/decoder。
动态重算所有上层非线性，因此接口贡献不等同于条件d因素，且上层贡献不等于方向贡献。
它们是激活混合，不保证自然历史可达，未评估混合模型的任务AUC。

预定稳定性要求两个数据集各3seed有符号贡献均>0、各数据集均值>=.05，两参照分别判断，
总体要求I→N与S→N都通过。三seed是实验重复单位，不把32query当成32次训练。

| 项目 | I→N | S→N | 总体 |
|---|---|---|---|
| 条件读出方向对归一化C | FAIL | FAIL | FAIL |
| 条件读出幅度对强递归率 | PASS | PASS | PASS |
| 条件历史变化对归一化C | FAIL | FAIL | FAIL |
| 完整非线性历史表示接口对qualified率 | PASS | PASS | PASS |
| 完整非线性上层模块对qualified率 | FAIL | PASS | FAIL |
| 两模块各自对归一化C_native | FAIL | FAIL | FAIL |

幅度对强递归率的三seed平均贡献，Wiki/Reddit相对初始化+6.60/+10.42个百分点，
相对打乱监督+26.74/+25.17个百分点。幅度同时含全局增益和路径间相对范数，不能宣称
只是统一logit放大或唯一原因。方向对C的Wiki三seed贡献有正有负，Reddit均正但均值
低于预定.05，因此不能用cosine更负挽救方向判据。

完整模型接口对qualified率的三seed平均贡献，Wiki/Reddit相对初始化+15.10/+19.79
个百分点，相对打乱+10.42/+16.15个百分点，所有seed为正。上层相对初始化在Reddit
seed101为−4.69个百分点，保留负例，不能只凭均值宣布稳定。

| 数据集 | 完整qualified I / N / S | 归一化C_native I / N / S |
|---|---|---|
| Wikipedia | 7.29% / 31.25% / 0% | 0.2479 / 0.2152 / 0.1952 |
| Reddit | 7.29% / 33.33% / 0% | 0.2597 / 0.3052 / 0.1387 |

C_native=(|ep|+|ec|-|ea|)/(|ep|+|ec|)，允许负值、不截断、对统一正logit缩放不变；
非线性下含交互，不是纯角度指标。Wikipedia强抵消率增加但C_native下降，是反对
“抵消率提高就代表几何抵消比例更高”的直接例子。

6项专门检查+92项回归通过。独立审计重算3072个条件组合、1728个非线性组合，全部8640
logit原生重放另加540次固定前2query的新鲜复核，最大误差均0，容差未放宽；576个原模型
对角复现旧效应/标签及w/d向量。五个既有完整证据包逐文件保留，不改src/vendor/旧协议/
旧报告。新协议、完整逐seed结果、代码、原生logit、资源与图在
[训练因素验证报告](explore_outputs/tgnn_mechanism_discovery/TGAT_TRAINING_FACTORS_REPORT.md)。

可支持的结论是：任务训练提高了这些固定案例达到绝对效应门槛的强抵消率；条件读出幅度
与完整非线性历史表示接口都有各自稳定贡献，尚不支持把增益主要归因于方向更相反。
这两个层面的贡献不能相加成一个唯一训练因果解释，损失函数为何推动这些变化仍未解决。

## 36. 应用转向：有符号成对交互解释器候选

2026-10-17，用户明确选择通过历史抵消机制做更好的explainer。新候选在冻结TGAT上解释
两件历史事件一起删除对预测的作用。每个查询固定六个候选事件，两端点各取三个最近可见
一跳事件；比较方法共享原生模型基线及六次原生单事件删除结果。单事件相加对照假设事件
互不影响；候选方法从已验证的一层历史响应估计两事件同时删除的顶层交互，并补到真实单事件
结果上，输出正负单事件效应及交互项。按此预测选择能保留原预测的事实删除对，或压低
原预测类别概率的反事实删除对。

使用QIEA-TGX公开TGAT目标表与本仓库对应的Released TGAT权重，Wikipedia/Reddit各40个
哈希固定目标。目标与候选事件仅按输入/时间选择；所有方法的选对文件在原生15对评价结果
计算前双数据集统一封存。固定recent-K=10、严格过去、无补位删除。Published QIEA的候选
范围和子图评测口径不同，不能和论文数字直接比较。

| 指标：候选减同预算相加对照 | Wikipedia | Reddit | 双数据集判据 |
|---|---:|---:|---|
| 成对logit MAE改善 | +0.1198 [0.0839,0.1611] | +0.0722 [0.0557,0.0899] | PASS |
| 事实概率误差改善 | −0.0005 [−0.0020,+0.0004] | +0.0024 [+0.0001,+0.0065] | FAIL |
| 反事实目标概率增益改善 | +0.0450 [0.0095,0.0986] | +0.0108 [0.0047,0.0180] | PASS |

区间是查询单位10,000次固定随机种子bootstrap，40个查询/数据集，15对事件不是独立
样本。成对MAE在两数据集各40/40查询改善。反事实选对不同的查询只有17/40和15/40，
其中分别16/17、13/15改善；多数情况下两方法选择相同。Wikipedia反事实平均增益的一半
来自一个大改善例，去掉后均值仍+0.0225（事后敏感性描述，不替换原判据）。

反事实目标概率增益Wiki从0.1570→0.2020，Reddit从0.1144→0.1252。翻转率Wiki
15%→17.5%，Reddit保持7.5%，不能宣称翻转率跨数据集改进。事实解释Wiki相加误差
0.0019、候选0.0024，负例保留。无与QIEA/TempME/T-GNNExplainer同口径强基线比较，
无TGN或更大解释子图验证；这里只支持“固定六事件成对反事实局部试验更好”，尚不能
称为一般更好的TGNN explainer。

4项专门检查和独立审计通过；审计80查询、1200原生成对结果、60固定首例新鲜重放、
320解释选对检查，最大误差0。完整协议、全部原始logit、逐查询结果、代码和图见
[有符号成对交互解释器报告](explore_outputs/tgnn_mechanism_discovery/TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md)。

## 37. 有符号成对解释器：剩余目标验证

冻结第36节方法与判据后，对互斥的剩余公开目标验证。原定全60目标/数据集协议在输入阶段失败：
Wikipedia目标17069只有不足六个一跳历史事件；未产生该协议的解释选择或成对结果。
保留失败记录，另在结果计算前锁定“满足同一六事件输入条件”的验证：Wikipedia 59/60、
Reddit 60/60，无补位；结论有明确的可评估目标条件。

双数据集选择文件在1,785个原生成对结果之前封存。成对logit MAE改善Wiki +0.07591
[0.05566,0.09967]、Reddit +0.06570 [0.05252,0.07994]，预定双数据集门槛PASS。
反事实目标概率增益改善Wiki +0.03418 [0.00610,0.07504]、Reddit +0.00439
[0.00151,0.00816]，门槛PASS。事实概率误差虽然点估计两边均改善，但Wiki 95%区间
跨零，双数据集门槛FAIL。所有区间均按查询而非事件对作10,000次固定种子bootstrap。
Reddit反事实翻转率持平20%；Wiki最大单例占平均反事实增量较大，留一后均值+0.01926，
不能夸大普遍性。

独立审计119查询、1,785原生成对结果、60新鲜重放、476选对检查全部通过。
原全60协议仍失败，不能由新条件验证“修复”；先导与本轮不合并救援事实指标。
未跑与已发表TGNN解释器同口径对照，无更大子图/TGN复现。详见
[剩余目标验证报告](explore_outputs/tgnn_mechanism_discovery/TGAT_SIGNED_PAIR_VALIDATION_REPORT.md)。

## 38. 原生比较框架：TGNNSHAP host

研究者要求先搭建现成的近期 explainer 框架，其他方法保留原生实现。因此撤换
此前提议的 T-GNNExplainer host，采用 TGNNSHAP 作者仓库固定版本
`0d9bbb0236ac19cb3ba2541f6745f074d45ddf1d`。TempME/T-GNNExplainer/QIEA-TGX
是该框架作者自带移植版，必须披露；TemGX/CoDy/TempME 各自官方入口另行保留。

新增 `explore_outputs/tgnn_sota_comparison/native_framework/`：直接调用原生
factory 和 evaluator、固定共同 targets、逐目标失败 ledger、五 seed fidelity 表、
Ours 插件接口。主度量为原生 `fidelity_plus_logit=abs(z_without-z_full)`，不是旧
概率差，也不能混填论文数字。原生 source 未改；独立 SHAP API bridge 保留4400
采样和 l1_reg=False，兼容作者错误的 `__call__(nsamples=...)` 用法，等价测试通过。

真实原生代码的合成 smoke 通过：随机权重、8事件、52个原生网格点；8项契约测试
通过。三种官方 CLI 的 --help 通过；三种 host adapter 导入通过。
这些只证明基础设施可用。默认 Wikipedia 数据/兼容 checkpoint 尚未准备；
Ours 依赖旧版 TGAT 内部状态，**还未移植**；CoDy/TemGX 尚未接入共同 host；
TempME/navigator 训练资产未准备。因此无正式完整六方法结果，不能声称胜过 SOTA。
下一阶段先移植并验证 Ours，再做真实数据端到端 baseline smoke 和公平比较。
见[框架说明](explore_outputs/tgnn_sota_comparison/native_framework/README.md)及
`runs/native_framework_smoke/verification.json`。

## 39. Ours 已按 native 接口移植并真实试跑

研究者明确要求运行 Ours、按对方框架调整。新增 `native_framework/ours.py`：两层
DyGLib-TGAT 的第一层 projector 输出捕获、原生单事件删除响应叠加、原生顶层
attention/projector/head 重算。候选覆盖全部计算子图事件，从六选二扩展为每个
cardinality 的确定性贪心组合；选择目标改为原生 absolute deletion logit。
这是显式的新变体，不能称旧试验完全不变。固定代码在
`runs/ours_native_v1_locked/ours.py`，SHA256
`f6f5932b34a2e8e1f1913a1e890579841cd1e0d232d50ede77e4e70e873c7350`。

原生训练缺少兼容权重，已用作者 Wikipedia 默认配置和未修改 train 函数提交
Slurm26532，输出 `runs/native_wiki_train/`。训练默认100 epoch、patience15，独立
目录避免作者训练函数的相对路径 rmtree 影响已有文件。第一轮首次 checkpoint 在
解释结果产生前冻结至 `runs/native_wiki_epoch1/`，用于 provisional 端到端试跑。

实际输入审计发现 native 训练70/15/15、解释 loader80/10/10：不同的归纳节点抽样
导致原始10目标中7个属于实际训练集。该原生诊断26533原样保留，不作为 heldout
结果。另在解释结果前按实际 trainer temporal test pool + native selector seed42
锁定10目标，全部不在训练集；见独立修正协议 PREREG_OURS_NATIVE_HELDOUT.md。

真实 heldout26534完成10/10，60–324候选事件，primary threshold0.172012832936，
native fidelity+均值4.112323439（绝对logit变化，不是概率，不是五seed表格）。
单事件一致性最大误差9.5367e-7；独立重新计算520个预算点，最大差3.6340e-7。
无SOTA基线比较；这是第一轮训练权重的 provisional 单seed先导。
合成移植核对与更新后的9项契约测试通过，最终表格拒绝 provisional checkpoint。

**仍在运行的链条**：26532完整原生训练 → afterok26535同一候选/同一10测试目标
复跑最终checkpoint → afterok26536独立重放审计和生成报告。下一次继续先查
`squeue/sacct`、`runs/ours_native_heldout_complete/REPORT.md`，不要重复提交训练。
结果与原始记录见[首次真实运行报告](explore_outputs/tgnn_sota_comparison/runs/ours_native_heldout_epoch1/REPORT.md)。

## 40. 完整权重与10样本比较（2026-10-17）

26532/26535/26536均 COMPLETED，不要重复训练。最终checkpoint SHA256
751e8f762d400273ee6a2bf129e39dbf9a372cbace7b7846654bf41efbd64776；
Ours同一10个时间测试目标native Fidelity+均值8.8958124161，520点重放通过。
用户现在只要10样本先比较，不跑全量，不为胜出更换目标或调指标。
26541原生TGNNSHAP完成10/10，均值3.2049521923；Ours逐目标10/10更高。
独立审计脚本native_framework/audit_pilot10.py完成两方法1040点重放，报告
runs/native_pilot10_shap_comparison/REPORT.md。26542为host作者QIEA-TGX
10样本比较（25分钟上限），26543为依赖其成功后的三方法审计；继续先查状态。
其他四方法尚未比较，不能宣称beat全部SOTA；其缺权重/缺接口原因见
PILOT10_COMPARISON.md。原五seed table.py不变，新增脚本明确是单seed先导表。

40节续：26542和26543均已COMPLETED。QIEA-TGX宿主作者移植版10/10成功，
Fidelity+均值2.8164800644；Ours相对TGNNSHAP及QIEA均逐目标10/10胜。
三方法独立重放共1560个预算点评估通过，最大误差8.41065e-7。最终10样本表
在explore_outputs/tgnn_sota_comparison/runs/native_pilot10_comparison/REPORT.md，
summary.json中ours_beats_all_requested_baselines=false，因为TemGX、CoDy、
TempME、T-GNNExplainer四项仍未做同条件比较。无运行中的本轮任务，无全量
或额外训练。不要重复提交已完成任务，也不要把小样本结果说成全面beat SOTA。

## 41. 用户指出fidelity应按概率百分比汇报：已核对并重评

之前8.8958是absolute-logit fidelity，不是百分比；原10/10逐目标胜出仅对
这个指标成立。按TemGX README的max(0,p_full-p_removed)对同一冻结解释、
checkpoint、10目标、17.2%预算重评（未重新搜索或调参）：Ours52.1425%、
TGNNSHAP6.9966%、QIEA宿主移植版4.1687%；不截断的signed drop分别
42.9515%、6.8335%、3.9832%。概率clipped指标下相对两基线均7胜1平2负，
不是10/10。Ours有3例删除后链接概率上升，原absolute指标也把其算成正分。
新脚本native_framework/rescore_probability_pilot.py；报告
runs/native_pilot10_probability_rescore/REPORT.md，包含CSV哈希、sigmoid一致性
检查和全部逐目标分数。此为用户要求后的post-hoc重评，不是TemGX论文表复现；
论文/README/code存在logit/probability及retain/remove差异，不可再笼统声称已对齐。
四项其余基线仍未运行，本轮没有新增训练或解释搜索。

## 42. 重大纠正：撤回beat原版/SOTA结论

用户质疑基线异常低。已发现任务/指标不一致：Ours优化删除后absolute-logit
变化，TGNNSHAP论文主指标是保留预测的负绝对误差及整条曲线AUC；QIEA宿主
调用factual=True。此前换成概率也没有解决协议不一致。重新native前向三方法
十目标、zero/mean两种扰动共3120点PASS：TGNNSHAP在保留式指标与AUC上均
胜过Ours。zero保留误差Ours10.0397pp vs SHAP3.0711pp；mean为7.1441pp
vs1.8421pp。QIEA实际解释平均13.2条，Ours/SHAP23.2条；预算只是同一上限。
撤回之前原版/SOTA优越性结论，不要引用旧52%vs7%作为已经证明beat原版。
证据：explore_outputs/tgnn_sota_comparison/runs/native_pilot10_protocol_audit/
REPORT.md、summary.json；脚本native_framework/audit_protocol_mismatch.py。
COMPARISON_CLAIM_STATUS.json=WITHDRAWN。README和旧报告加了显著撤回说明；
旧报告原文另存REPORT.before_protocol_audit.md，原数值与哈希不改。无训练/
搜索新任务在运行。下一步先明确保留式vs反事实删除式，验证对应原版分支，
不要换有利指标宣布成功，也不要误把重放PASS当成公平性/复现PASS。

## 43. TGNNSHAP术语纠正（2026-10-18）

不能把TGNNSHAP算法直接说成factual搜索；其本身是Shapley/Owen归因。
我们实际只跑shapley_event→ShapleyExplainerEvents，按绝对Shapley值排序。
论文主要评估保留式fidelity；我们的首轮给该归因结果做了删除评测，并未
让SHAP进行counterfactual搜索。Feature版本完全没跑。Event/Feature是
解释粒度，factual/counterfactual是任务；二者不能混为一谈。
归因方法可以在清楚统一的删除协议下合法比较，目标不同本身不足以证明
比较不公平。先前撤回仍有效，理由是原版协议/复现未建立与过度结论；不能
把保留式落后推导为正确反事实比较必败。详见COMPARABILITY_REPORT最新条目。

## 44. CoDy加入反事实比较名单（2026-10-18）

用户明确要求加入CoDy。当前名单为Random、QIEA仓库GreeDy、QIEA-TGX(CF)、
CoDy、TGNNSHAP(Event)、Ours。见tgnn_sota_comparison/COUNTERFACTUAL_PILOT_PLAN.md。
本轮只核对源码和更新比较范围，未运行新实验、未完成CoDy模型接口。
官方CoDy搜索删除事件实现logit符号翻转，优先较小翻转集合，explain接口没有
外部固定删除预算参数；candidates_size不是删除预算。原生TGAT删除后重建邻居
采样器，不能假定等同旧DyGLib zero-mask，也不能直接加载不同结构checkpoint。
下一步接入必须先确定共同删除语义和预算，保留原生搜索或显式标注有界变体；
禁止事后裁剪/补齐集合或排除超预算样本。仍仅限10样本先导，未启动完整比较。

## 45. 按用户要求迁入QIEA native并只做deletion（2026-10-18）

用户确认可以复制旧项目，且更正为只有deletion、不做addition。已从
LLM_Counterfactual_for_gnn/QIEA-TGX复制1751文件到
explore_outputs/tgnn_sota_comparison/sources/QIEA-TGX-native，全部hash一致，数据软链
展开为独立文件，包含Wikipedia/Reddit与TGAT/TGN预训练。未改原项目。缺少的5个TGN
导入模块另从旧T-GNNExplainer复制并记录manifest；启动器兼容旧包名，没有修改
官方QIEA搜索。新入口qiea_native/README.md，旧native_framework仅作历史审计。

固定原生Wikipedia/TGAT cf_existed列表前10行，默认10%删除、500次QIEA搜索、
func_index1。用原生preserve-list过滤语义（recent-K后过滤、压紧、不回填），
不再用DyGLib或旧机制overlay。所有10目标正确预测，但不是新认证的temporal test。
目录runs/qiea_native_deletion_pilot10_v2。原生QIEA、GreeDy、Random直接调用官方函数；
Ours接入原生模型并验证每例empty/singleton identity。CoDy官方树搜索接QIEA模型和
共同候选集，显式加删除cap的temporal策略，max_steps200；必须披露此接口适配。
TGNNSHAP(Event)的原生imputation接口尚未完成，不能替换成普通KernelSHAP冒充。

10样本fidelity单位pp：QIEA39.13583225，GreeDy39.32965523，Ours35.48058313，
CoDy适配29.13843067，Random原生500次搜索23.51197768。Ours未beat QIEA/GreeDy，
不得在这10例上调到赢再宣称验证。CoDy实际集合较小，保留数量和逐例证据。
首个准备失败因缺旧包导入；Random首轮因numpy.float32 JSON序列化失败，用原seed
和配置仅修复JSON重跑，旧输出保留。作业26558（前3方法成功、Random写盘失败）、
26559（CoDy完成）、26560（Random修复完成）。无需重新训练或重复提交。
最终独立审计与报告在上述目录audit.json / REPORT.md。

## 46. 第一条机制引导组合搜索完成（2026-10-18）

用户明确选择第一条，不做真实前向校正或QIEA引导。新分支
exp/qiea-mechanism-combination-v1；候选代码combination_v1/，锚点qiea_native/ours.py
保持不变。beam4、每层单/双事件扩展、一轮单事件替换、每目标最多50000个集合评分。
保留旧贪心路径，保证仅surrogate目标不降，不保证真实fidelity不降。共享N+1个原生
singleton查询与N+1个first-layer batch，三个方法选定集合后才作联合真实评分。

开发为此前10例；验证固定原生cf_existed列表第11–20行，且QIEA按原始CSV行号取
hop缓存。两组无重合，但不是认证temporal test。代码/协议/目标先锁定，无调参。
4项搜索测试通过。26561开发完成1分钟，26562验证+原生QIEA/GreeDy完成2分25秒，
26563独立审计完成8秒。所有作业COMPLETED，无训练/后台实验。

fidelity(pp)，开发/验证：旧机制贪心35.48058/33.63509，相加+新搜索24.19175/27.79906，
机制+新搜索44.19770/35.19962，原生QIEA39.13583/33.78820，原生GreeDy39.32966/35.06310。
验证新vs旧+1.56453pp，2赢8平0输，配对bootstrap95%[0,3.93272]；机制vs相加+7.40056pp，
6赢4平0输，区间[1.65172,14.43215]；vsQIEA+1.41142pp，区间[-1.64572,5.70015]。
严格“两个主要比较区间都为正”的gate未通过，不能宣布稳定beat原生/SOTA。
GreeDy验证row3和row7 round预算比共同floor多1，不能拿均值作严格同预算主张。
验证2例触及50000 surrogate上限，不增预算重跑。开发1例真实效果下降，保留证据。

独立重新加载模型重放100个解释PASS，来源与计划hash PASS。结果目录
explore_outputs/tgnn_sota_comparison/runs/qiea_combination_v1/REPORT.md、analysis.json，
完整选择、搜索评分landscape与源码归档均保存。不要覆盖冻结代码或在这20例上调到赢。
仅完成用户选择的第一条；第二条真实前向校正未执行，TGNNSHAP-QIEA接口仍待接入。


## 47. 跨模型原生CF扩展：两轮候选完成，四组全胜未达标（2026-10-18）

用户授权尝试其他dataset/model，要求先counterfactual四个都打过。按既有四对手
QIEA/GreeDy/CoDy/Random解释，并异步告知用户；用户未另行指定。实际跑Wikipedia/Reddit
×TGAT/TGN。Random是控制而非SOTA；CoDy是官方搜索+既有QIEA/cap适配，不是原论文整表复现。
分支exp/qiea-cross-model-cf-v1。只复用原生预训练权重，无训练；冻结来源没有修改。
本节取代第46节“真实前向校正未执行”的当前状态描述（保留其历史记录）。

主目录cross_model_v1与runs/qiea_cross_model_v1；预算分配扩展在cross_model_v2与
runs/qiea_cross_model_v2。任务CF-existing positives，仅deletion。Fid=100*(p_full-p_deleted)，
概率百分点，无abs/clipping/相对百分比。原生CSV行0..9开发，20..29验证，在解释搜索前锁定。
各组10例/队列；验证与本轮开发不重合，也避开旧Wiki TGAT验证10..19，但不是认证temporal test。
两个候选共用验证样本，不能按结果选最优版本再宣称未触碰的验证，更不能新增小批次直到赢。

候选过程：先把旧机制+组合搜索迁移四组。TGN冻结checkpoint memory（原生forbidden_memory_update），
保留其批次耦合head mask行为；使用原生3*K batch槽响应叠加，不冒称同一TGAT上下文数学公式。
初始Reddit空/单事件恒等失败：NumPy2标量与数组promotion以及递归邻居时间dtype影响小数时间戳。
新TGAT适配器保留root float64与recursive neighbor float32，新TGAT/TGN顶层时间差按原生array语义。
失败attempt0及源码保留，原生源码未改；修正后40例identity最大7.629e-6、14个联合重组检查PASS。
Wiki TGAT旧开发44.197697463678196完全复现。不要修改冻结qiea_native/ours.py来追溯覆盖旧实验。

第一轮校正候选：机制beam4/50k surrogate提案，原模型查询原winner与top64，然后native best4的
加/删/替换/双加邻域，按机制评分每轮查询16个；含空集和singleton共<=500 native full queries；
总surrogate unique sets<=60000，partial layer计算另外记账。提高真实分数不保证超过外部基线。
第二轮只改初始搜索预算分配：每个删除规模均分剩余预算，60%加法/40%替换；大集合pair/swap
shortlist为top6 directional+top6 absolute singleton（补至12）；<=32剩余事件则全部。保持同样
50k初始/60k总surrogate和500 full-query限额。原因是旧搜索大N时在size2..4提前耗尽预算。
第二轮由开发证据提出，在读取第一轮验证均值/逐例比较之前冻结。没有修改已选方法/目标。
4个原搜索测试换用新搜索通过，N200 cap20覆盖全部20个删除规模检查通过。

验证结果(pp)，行序WikiTGAT/RedditTGAT/WikiTGN/RedditTGN：
校正v1：22.56761/73.99307/33.99892/41.11137（精确值见JSON）；
预算v2：22.56761/74.10125/36.35778/45.18151；
QIEA：30.8664/72.8515/42.5045/69.6199；
GreeDy：23.6275/72.3590/32.0670/56.4857；
CoDy：14.4890/22.4485/30.8448/10.7818；Random：17.9550/14.9865/30.9712/10.3847。
两版均仅RedditTGAT均值胜全部四对手。不要报四组全胜，不要将旧开发表当最终验证表。
GreeDy原生round与floor共同预算不同的行均保留标记；它有时允许多删1个，不偷偷削弱baseline。

来源/计划hash验证PASS。v1三个审计共600次重放（含重复基线）；v2额外80解释独立重放，
概率差最大0。原生冻结TGN记忆检查PASS。审计初始import run解析到旧qiea_native runner而失败，
用新audit_fixed.py/finalize_fixed.py修复导入路径；不改被冻结原脚本/选择结果，失败日志保留。
作业26564..26597中成功最终审计为26592/26593/26594/26595，最终报告26596，事后诊断26597。
全部作业结束，无训练/后台实验。源码快照、两轮协议、原始selection/landscape/decision结果均在runs。

事后失败定位（仅4个每组最大缺口案例，不能当总体频率）：WikiTGAT event155806，我们7.43pp，
QIEA90.80pp；机制评分本来也更喜欢QIEA集合，但搜索从未访问它。RedditTGAT类似漏搜。
两组TGN最大缺口案例则还存在机制评分错序：即使给出QIEA高价值集合，近似评分也偏向错误集合。
见missed_sets_diagnostic.json；只在解释选择完成后诊断，没有用于修改两版。
当前证据支持“存在搜索漏解与联合评分失真”，不支持通用TGNN explainer已超越SOTA。
下一次研究应针对这些失败模式提出新方法，并保留当前所有阴性结果和多版本验证边界。


## 48. 抵消的上下文敏感性诊断：完成，预定增量价值门槛未通过（2026-10-18）

用户从explainer排名转向机制研究，并明确OK开展“原始抵消是否预测上下文变化后事件影响变化”的实验。
分支exp/cancellation-context-diagnostic-v1；候选代码、协议、原始结果都在
explore_outputs/tgnn_mechanism_discovery/context_diagnostic_v1/。未修改旧机制代码、vendor、模型权重，
未做训练；不要把这轮解释成QIEA/GraphMask/GNN-LRP等SOTA对比或预测错误诊断。

协议：原始未重定时TGAT、K10、Wikipedia/Reddit，旧exact-condition前40目标作开发，
每组固定60新目标验证。每个query以种子20261018哈希选3个根历史事件C作为独立上下文mask，
另选至多12个有>=2物理路径的事件B；B不能是C。mask为recent-K后过滤、压紧、无回填。
标签Y=mean_C abs(D(B,H masked C)-D(B,H))，D是原生logit删除影响；不是fidelity或错误率。
原始上下文路径特征和全部预测先锁定，随后才计算两组验证标签。每query总训练权重1，
按query配对bootstrap10000次。Ridge(alpha10)与ExtraTrees(256,depth6,leaf10)无调参。
对照包含净影响、logit/置信度、事件年龄/历史规模/路径数/频率/局部变化范数，进一步加入
直接作用、路径绝对幅度总和与最大值、非线性交互幅度。候选只加相反符号与归一化释放量。
正方向预设为抵消越强、敏感性越大；另有基于强度对照残差的方向检查。所有门槛事先固定。

准备失败26599：原selector先为每target选择一个endpoint，再排除以前context，Wiki剩0。
未生成新计划或计算新模型分数，attempt0/保留源码、协议和失败。结构inventory作业26600
在选endpoint前排除已记录目标/context，发现Wiki62、Reddit3756新context。
按原种子优先序各取60。该pre-outcome sampling amendment改变条件总体，明确披露；没有按结果补抽。
主作业26601完成3m01s，峰值约1.99GiB。Wiki60适用，Reddit59/60（1例无多路径B保留不补抽）。
验证共1383事件/query对、4149个context/event扰动对；全部开发+验证2327对、6981扰动对。

结果，相对路径幅度强对照的MSE降低百分比（不是fidelity百分比）：
Wiki Ridge -0.04344%，Trees -0.40753%；Reddit Ridge +0.53876%，Trees -0.21781%。
四个配对95%区间都含0，两数据集gate均false，replicated_gate=false。
正方向残差乘积Wiki CI[-0.00032975,0.00047013]；Reddit[0.0000001085,0.00076002]虽略为正，
不能替代未通过的预测误差比较。没有证明抵消在这些控制变量以外提供稳定的上下文敏感性预测价值。
也不能把阴性结果解读成所有抵消机制无用途，或换指标/样本/模型直到赢。

6项旧exact-route测试通过（unittest初次发现0项，不计验证；按项目函数测试方式真正执行6项）。
原生恒等/部分路径hook、空mask/未来事件无影响、代码/资产/预测hash、raw代数、独立bootstrap审计PASS。
完整重组最大误差3.8147e-6；独立重放每数据集前2验证query、开发smoke精确重复。
初始exclusion glob未含nested signed-pair计划和TGN前缀清单；supplementary_exclusions.json额外审计
确认无target重合、TGN无context重合；signed-pair清单没context字段，不能声称其context独立认证。
所有历史可能共享端点/历史；bootstrap只按query，不代表图独立、新检查点或未来时间泛化。
当前execution.json=COMPLETE、scientific_gate=NOT_MET、audit=PASS；无运行作业。
REPORT.md含完整表与适用范围，source_lock/prediction_lock/模型/原始结果/源归档均保留。


## 49. 研究去留评估：建议暂停主线投入，保留成果（2026-10-18）

用户OK授权的是不新增实验的研究去留评估。本轮只读已有结果和原始文献，新增
explore_outputs/tgnn_mechanism_discovery/research_viability_20261018/REPORT_ZH.md
及evidence_manifest.json；没有训练、推理、补跑统计或修改冻结资产。

建议暂停以抵消作为主论文方向继续投入，而非判定所有结果无价值。必须保留三项正证据：
原始TGAT物理路径抵消；历史端点平衡AUROC .6701/.6403且两组增量Brier区间为正；
六选二独立适用验证的CF概率收益改善。历史平衡联合gate失败是Reddit未达.65，不能再概括为
When完全无信号。训练方向稳定增强未成立；最新诊断对照已经含路径幅度/交互信息，不能
把抵消特征的增量检验阴性说成所有路径信息无用。

定向阅读发现直接前作On the Limit of Explaining Black-box Temporal Graph Neural Networks
(arXiv:2212.00952)：在规定扰动类/输入范围/DBN解释目标下构造不可识别反例；主要实验为
静态GNN，未复现我们的原始TGAT物理抵消测量。DeepLIFT、GNN-LRP及LLM补偿研究也限制
一般性新颖主张。具体物理事件复用干预仍有区别，但有限检索不能认证首次性。

没有推荐新的决定性实验；现有证据不足以为换终点、正则训练或更多榜单调参提供优先依据。
建议先选独立重要问题，后决定是否复用工具。报告列出明确重启条件，不等于授权持续试验。
这是研究优先级建议，不是投稿结果预测。旧协议/结果/失败记录全部保留，不重写历史结论。

## 附录：独立工作树的 query 路径与 affine factorial 诊断（实验日期 2026-10-16）

本节于 2026-10-19 合入归档，保留这批既有样本上的探索性诊断；不替代第49节的最新研究去留评估。
在原 Wikipedia/Reddit full-panel100 的前 20 例中，各自测完整 non-boundary panel，
no-backfill。既有 root-query patch 同时修改 attention-score query、pre-LayerNorm
query residual、最终 merger 的 root-state skip；本轮拆分这三条路径并运行其所有组合。

- Routing-only raw L1 restoration 中位数：Wikipedia −0.01505、Reddit 0.01363，两者
  bootstrap 区间均跨零。
- Merger skip：0.04654、0.17228，两者区间均为正；说明 query 恢复不只涉及打分。
- Residual/skip 相对 routing 的 paired advantage 在 Wikipedia 更清晰，Reddit 区间
  跨零；预定跨 setting 单一路径优胜标准未满足，不能声称 residual/skip 普遍主导。
- Packet+完整 query raw restoration：1.42649、3.55931，均 20/20 为正。
  Packet×query signed effect factorial 的 L1 非零，但不能据非负范数声称正 synergy。
- 用自然 outside baseline 的同一个 affine decoder 读取全部历史/删除状态后，重组
  L1 相对自然值的逐例比值中位数为 0.60091、0.52647；这不是因果解释百分比。
  非线性 residual 比值约 0.683，不能忽略 decoder。

两组共 5,075 个 event masks；最大 identity error 9.54e-7（预定容差 1e-5）。
39/39 回归测试、独立算术复核、smoke 精确重复均通过。保存了代码/config/protocol
快照及运行、数据和 checkpoint hashes；原基线 commit 为 `54b6353`。

本轮将 why 收紧为：历史 packet 与 root 历史状态经多条通路共同改变 event response，
最终 decoder 进一步调制。仍缺交互发生层、自然必要性和可预测发生条件。下一项判别为
固定 affine decoder 下的 packet×query factorial，然后分离 packet key/value 与
LayerNorm/merger，并在新 case 上预测强、弱、消失条件。本轮不建立 explainer 失败或
预测伤害，也未完成新 explainer/模型。

详见 [WHY_QUERY_PATHS_REPORT.md](explore_outputs/tgnn_mechanism_discovery/WHY_QUERY_PATHS_REPORT.md)
和 [PREREG_WHY_QUERY_PATHS.md](explore_outputs/tgnn_mechanism_discovery/PREREG_WHY_QUERY_PATHS.md)。

### 同日后续：affine decoder 下的 packet×query factorial

第一轮结果后，另行冻结 `PREREG_WHY_AFFINE_FACTORIAL.md`，在同一批 40 例、相同
5,075 个 masks 上重测，未覆盖第一轮输出。这是后续探索性检验，不是新增独立样本。

固定同一个 outside-baseline affine decoder 后，packet×query signed deletion-effect
interaction 的 L1 中位数：Wikipedia 0.12038 [0.06448,0.20869]，Reddit 0.52648
[0.33604,0.75005]；两组均 20/20 超过预定 1e-4 数值 floor。

若被重算的顶层 root module 对 packet/query 联合 affine，则各 baseline/deletion
的 factorial 均为零，删除响应 factorial 也为零。当前结果因而支持部分交互已在
顶层 module 内形成，不能全归因于最终 decoder。自然与 affine 交互差异仍明显，
不据此忽略 decoder，也不将范数比值解释为因果贡献比例。

自然 replay、self-null 和第一轮所有对应数值的最大复核误差为零；独立算术复核、
bootstrap 重算通过。下一项判别收敛为顶层 softmax / LayerNorm / merger 的相对作用，
再建立自然历史中的强、弱、消失条件。详见
[WHY_AFFINE_FACTORIAL_REPORT.md](explore_outputs/tgnn_mechanism_discovery/WHY_AFFINE_FACTORIAL_REPORT.md)。
