# TGNN 历史信息利用机制：研究结果与待解决问题

> 用途：提供给其他 AI 或研究者讨论，无需阅读聊天记录。
> 实验记录日期：2026-10-13。
> 追加更新：2026-10-14 TGN 同口径采样重组复现，结果见第 19 节。
> 状态：已完成一轮受控诊断、跨数据集 TGAT 复现、机制定位及独立 TGN holdout 验证。
> 本文区分实际结果、解释假设和未来实验，不将候选机制或原创性判断当作已证实结论。

## 1. 我需要讨论什么

我希望研究 **TGNN 如何利用历史信息进行预测**，发现具有明确发生条件和可解释计算机制的行为。

当前优先方向是冻结 TGAT 上的 **Sampling-Gated Historical Dependency Recomposition（采样门控的历史依赖重组）**。

目前已重复观察到行为，也定位了一些能够恢复该行为的内部计算路径。尚未充分解决的问题是：

1. 为什么会发生？attention 竞争、历史表示、root query 与下游非线性分别贡献多少？
2. 什么条件决定重组的强弱、方向和消失？
3. 能否事先预测新 case 的行为，而不只事后解释？
4. 这些结果超出一般非线性交互常识的研究价值在哪里？
5. 与已有 temporal sampling、事件交互及 memory explanation 工作相比，创新边界是什么？

请批判性判断，不要仅因为结果稳定或名称新颖就认定是新的机制发现。

## 2. 项目背景与范围

- 本项目研究模型行为和机制，不以提出新 Explainer 为当前目标。
- Operation-Aware 是之前另一个项目，本项目仅复用了必要模型、数据和基础设施，没有将其研究主张作为本项目贡献。
- 原始候选包括 Sampling Cliff、Memory Compensation、Explanation–Prediction Decoupling、Historical Influence Reactivation、Temporal Memory Dominance。
- 当前主线检验 sampling-gated historical dependency recomposition 能否从 TGAT 推广到 TGN；
  TGN memory 干预保留为独立历史支线，本轮仅测采样重组。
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
