# TGNN 历史信息机制发现 Pilot

状态：候选研究计划，不代表现象已被发现，也不主张新颖性已经成立。

日期：2026-10-13。

## 1. 最终研究目标

目标不是再找一个 explainer failure case，而是发现并刻画：

> TGNN 在什么条件下、通过什么路径、以何种不连续或补偿方式使用历史信息完成预测？

旧项目只提供两类资产：

1. 冻结的 TGAT/TGN、数据和 checkpoint；
2. 旧项目中可以复用的历史事件处理、可见性检查和 receptive-field tracing 工程资产。

Operation-Aware Explanation 是之前的独立工作，不是本项目的研究问题、机制假设或贡献来源。
本项目只复用必要的模型、数据和底层工程能力。

第一阶段不开发新 explainer。主要证据来自冻结模型上的受控历史干预；已有 explainer
只作为次要读数。

## 2. 对五个候选现象的判断

| 候选 | 当前判断 | 是否优先 | 原因 |
|---|---|---:|---|
| Sampling Cliff | 最值得先做的模型机制候选 | 1 | 可用现有 TGAT 和新的受控 timestamp intervention 做最小边界干预；能够研究历史依赖路径为何发生离散切换 |
| Memory Compensation | 第二优先，潜在贡献很强 | 2 | 真正的补偿机制比 attribution/deletion 不一致更深，但必须先实现可信的 chronological replay |
| Explanation–Prediction Decoupling | 重要表型，不宜单独立项 | 作为两个主实验的读数 | 单独研究容易变成 explainer instability；只有当它能被 sampling 或 memory 机制解释时才有研究价值 |
| Temporal Memory Dominance | 适合作为 Memory 项目的机制分解 | 3 | 能回答 TGN 依赖 memory 还是当前邻域，但直接清零 memory 会产生 OOD，需要 state-swap/factorial 设计 |
| Historical Influence Reactivation | 概念有趣但暂缓 | 4 | 需要严格固定查询条件、建立可比的纵向 intervention effect，并用 trigger ablation 证明“重新激活”而非查询漂移 |

因此，不应把五个方向平行展开。Pilot 只保留两个主假设：

- H1：Sampling-gated Historical Dependency Switching；
- H2：Compensatory Memory Rewriting。

Explanation–Prediction Decoupling 是 H1/H2 的高价值表现，Memory Dominance 是 H2 的分解实验，
Reactivation 只有在前两者得到支持后才进入下一轮。

## 3. H1：Sampling-gated Historical Dependency Switching

### 3.1 比 “sampling 有影响” 更强的主张

待检验的不是“新增事件会挤出 Top-k 事件”，而是：

> 当同一个事件以极小时间变化跨过 Top-k 边界时，TGAT 实际依赖的历史证据是否发生相对于干预幅度不成比例的离散切换；这种切换是否由多跳采样路径放大？

这里的主要对象是模型的历史依赖，而不是某个 explainer 的输出。

### 3.2 最小边界干预

固定模型、目标查询、事件端点、事件特征和 `K=10`。对一个已满的采样窗口找到边界时间，
插入同一个 donor-valid 事件 `e*`：

- `P-`：时间放在边界外，`e*` 排名为 `K+1`，不可见；
- `P+`：仅移动一个很小的 `epsilon`，使其排名变为 `K`，并恰好挤出一个事件；
- `C-`：同样大小的时间移动，但两侧都在边界外；
- `C+`：同样大小的时间移动，但两侧都在边界内。

`P-/P+` 是 crossing pair，`C-/C+` 是 matched non-crossing controls。
`epsilon` 取相邻时间间隔的固定比例，并用 `nextafter` 避免时间戳相等造成的 tie-breaking 混杂。

分别在以下位置构造 crossing：

1. target 两端点的 root sampling boundary；
2. 第一跳事件形成的第二层 sampling boundary。

第一轮只使用单事件 crossing。多事件 addition、K sweep 和搜索算法均不进入主实验。

### 3.3 三层观测量

#### A. 采样路径

记录每个 occurrence 的 root side、depth、parent path、node、cutoff、slot、event ID 和 timestamp。

- 第一跳被替换事件数；
- 多跳 occurrence symmetric difference；
- unique-event Jaccard；
- 新暴露/被截断分支规模；
- 被替换事件在原路径中的 depth 和 multiplicity。

#### B. 预测

主指标使用 logit，而不是只看 probability：

`prediction_change = abs(logit(P+) - logit(P-))`。

同时保留 probability change、原预测类别是否改变和 prediction margin。

#### C. 模型历史依赖 profile

不把随机 explainer 作为主证据。对 crossing 两侧 receptive-field 并集中的事件，使用现有
causal single-event deletion-with-backfill 计算确定性的 signed deletion effect：

`I(e; q, H) = logit(q | H) - logit(q | H without e)`。

将全部 `I(e)` 对齐到相同 event-ID 并集，得到 crossing 前后的历史依赖向量。报告：

- Top-5/Top-10 weighted Jaccard；
- rank-biased overlap（RBO）；
- 归一化 absolute-effect distribution 的 Jensen–Shannon distance；
- effect sign flips；
- 进入/退出 Top-m 的事件与采样路径变化的对应关系。

已有 stochastic explainer 只在最明显和匹配的无现象案例上运行 10 个固定 seeds，回答
“explainer 是否复现模型依赖切换”，不负责发现现象。

### 3.4 H1 的判定规则

以下阈值是 pilot 的 continuation gate，不是自然定律：

1. crossing 必须实际造成预期的单边界替换；否则该 probe 无效；
2. crossing 的依赖距离相对 matched non-crossing control 的 target-level paired difference，
   分层 bootstrap 95% CI 下界必须大于 0；
3. 至少 20% 的有效 targets 同时满足：
   - `1 - RBO@10 >= 0.5`；
   - `abs(delta_logit) <= 0.1`；
   - 预测类别不变；
4. 上述方向至少在 Wikipedia 和 Reddit 两个冻结 TGAT checkpoint 上复现；
5. 依赖变化必须能被采样 occurrence/branch change 解释，而不是仅由 explainer seed 解释。

若只看到 prediction jump，而依赖 profile 同步变化，可称为 sampling sensitivity，但不是计划中的
decoupling。若只看到 stochastic explainer jump，而 direct intervention profile 稳定，则判为 explainer
问题，停止该主张。

### 3.5 H1 的真正潜在贡献

若通过 gate，研究问题应命名为 Sampling-gated Historical Dependency Switching，贡献是：

1. TGAT 的历史利用方式在 sampling boundary 上具有分段/切换行为；
2. 多跳递归结构决定局部边界变化被放大的条件；
3. 预测稳定并不意味着历史证据路径稳定；
4. 这为解释方法的比较提出 computation-graph-conditioned stability 要求。

这比“固定 sampling 不够好”或“解释不稳定”更强，也与 FLASH 的自适应采样动机保持区别。

## 4. H2：Compensatory Memory Rewriting

### 4.1 比 relevance/deletion mismatch 更强的主张

待检验的机制是：

> 删除一个确实造成早期 memory state 分歧的事件后，后续特定事件能否系统性地重新写入等价信息，使最终预测恢复？

仅观察“高 relevance、低 deletion effect”不构成补偿证据。

### 4.2 必须先通过的 replay identity gate

对 TGN 实现状态快照和严格按时间的 replay，快照必须覆盖：

- node memory；
- last-update timestamps；
- raw/pending message store；
- neighbor finder/history overlay；
- batch boundary 和同时间戳 tie-breaking 状态；
- RNG state（即使主推理应确定）。

不删除任何事件时，replay 后的每个检查点状态及最终 logit 必须复现原始运行：

- logit absolute error `<= 1e-6`；
- memory、last-update 和 message-store contract 全部一致；
- 连续重复两次结果一致。

任何一项失败，Memory Compensation 实验停止，不能用 frozen-memory 结果替代。

### 4.3 三条干预路径

对目标查询 `q` 和历史事件 `e` 比较：

1. Original replay：完整历史；
2. Frozen-memory structural deletion：保留原 memory，只从当前结构路径删除 `e`；
3. Chronological skip-and-replay：恢复 `e` 之前的状态，跳过 `e`，重放全部 suffix。

路径 2 只是对照；路径 3 才是历史反事实。

删除 `e` 后，记录每个 suffix event 后相关节点的 memory divergence。若 divergence 下降并且最终 logit
恢复，寻找最可能的补偿事件 `c`，再做第四条路径：同时删除 `e` 和 `c`。

### 4.4 补偿的操作化定义

一个案例只有同时满足以下条件才标记为 compensation candidate：

1. 删除 `e` 后在靠近 `e` 的状态检查点产生非平凡 memory divergence；
2. 随 suffix replay，divergence 或 probe effect 明显回落；
3. 最终 `abs(delta_logit) <= 0.1` 且类别恢复；
4. 删除候选补偿事件 `c` 后恢复显著消失；
5. 该效应不能由 sigmoid saturation、neighbor resampling 或 replay state leak 解释。

需要报告条件交互，而非只报两个 attribution 分数：

`interaction(e,c) = effect(delete e,c) - effect(delete e) - effect(delete c)`。

若多个事件共同补偿，可在单个 `c` 失败后测试一个预先限制为最多 3 个事件的小集合，不能做无界搜索。

### 4.5 H2 continuation gate

- identity replay gate 全部通过；
- 在预先选择的高早期-state-impact 事件中，至少 10% 出现可定位的恢复轨迹；
- 至少 10 个 targets 的恢复能被 single/double deletion interaction 复现；
- 方向在第二个数据集或第二个 checkpoint 上复现；
- frozen-memory 与 replay 的差异能用状态轨迹解释。

如果最终预测普遍恢复但找不到任何 suffix event/状态收敛证据，只能称为 robustness/redundancy，
不能称为 memory compensation mechanism。

## 5. 其余三个现象如何进入后续研究

### Explanation–Prediction Decoupling

不单独跑一个项目。它是二维现象图中的一个区域：横轴是 `abs(delta_logit)`，纵轴是历史依赖
profile distance。只有在 crossing、replay 或 state-swap 干预中稳定出现，才进入论文主张。

### Temporal Memory Dominance

在 replay 基础设施通过后，做 2x2 state/context swap：

| | 原 sampled context | 反事实 sampled context |
|---|---:|---:|
| 原 memory | A | B |
| replay 反事实 memory | C | D |

比较 `A-B` 与 `A-C`，并检查交互项。不要用全零 memory 或随机 memory 作为主实验，因为这会制造
训练分布外状态。Memory Dominance 更适合作为解释 H2 条件的 moderator，而非第一篇独立主张。

### Historical Influence Reactivation

只在合成序列中先做。固定 endpoint pair、edge features、negative candidate 和查询规则，追踪同一旧事件
的 chronological deletion effect。只有出现 high-low-high，并且删除中间 trigger 后最后的 rebound 消失，
才称为 reactivation。真实数据扩展放到下一轮，不占用本 pilot 的资源。

## 6. 两周执行与停止点

### 第 1 周：Sampling Cliff 决策

| 天 | 工作 | 交付/停止条件 |
|---|---|---|
| D1 | 冻结 source commit、模型、数据、checkpoint hash、targets；验证 sampler 取最近 Top-k；做 no-op/parity tests | 任何模型/采样 parity 不通过则停止 |
| D2 | 实现最小 boundary-crossing overlay 和 matched controls；添加 root/second-hop 合成测试 | crossing 必须只改变预期边界并保持其他输入合同 |
| D3 | Wikipedia 20 targets smoke，每个 target 2–3 个 crossing pairs | 检查有效率、成本和 effect 分布，不调 outcome 阈值 |
| D4 | 扩到 Wikipedia 50 targets；计算 direct dependency profile | 形成 crossing-vs-control paired 结果 |
| D5 | 仅当 gate 有希望时在 Reddit 冻结 checkpoint 上复现 | 作出 H1 go/no-go 决策 |

主计算预算建议：每个 target 最多 3 个 crossing pairs，每侧最多评估并集中的 Top-20 历史事件；
先缓存所有重复 model calls。以 target 为统计单位，不能把同一 target 的多个 events 当成独立样本。

### 第 2 周：根据第 1 周结果分叉

若 H1 通过：

1. 加入两跳 cascade 机制分层；
2. 在一个可人工验证的小型合成时间图上复现；
3. 对最强/最弱 matched cases 运行已有 explainer 多 seed 验证；
4. 冻结一个后续正式研究问题，不开始新 explainer。

若 H1 不通过：

1. 保留负结果；
2. 用 2 天实现并验证 TGN replay identity；
3. 对 20 个 targets、每个最多 3 个高 early-state-impact events 做 H2 smoke；
4. 只在 identity 与恢复轨迹都成立时扩展。

不允许在两周内同时大规模开展 H1 和 H2。

## 7. 统计与报告原则

- targets 按时间测试窗口、预测类别和 confidence strata 预先抽样，不按干预结果筛选；
- target 是独立统计单位；target 内多个 probe 先聚合；
- 使用 target-level paired/hierarchical bootstrap 95% CI；Wikipedia、Reddit 分开报告，再给 equal-dataset aggregate；
- 同时报 prevalence、effect size、失败率和完整散点，不只报均值；
- logit 是主要预测尺度，probability 是便于解释的次要尺度；
- 记录所有无效 crossing、replay failure 和 inconclusive cases；
- synthetic evidence 用于机制验证，real-data evidence 用于普遍性判断，两者不能互相替代；
- pilot 阈值只决定是否继续投入，不等于 confirmatory statistical proof。

## 8. 现有资产的最小复用边界

建议从旧项目的冻结 source anchor 选择性迁入以下工程资产：

- QIEA TGAT/TGN model loader 与严格 checkpoint loading；
- Wikipedia/Reddit configs 和 dataset loader；
- 历史事件 intervention 所需的底层数据结构与测试经验（新项目重新实现 overlay）；
- recursive receptive-field occurrence trace；
- query accounting、hashing、result journal 与 parity tests。

不要迁入：

- 旧 explainer 搜索器和其优化目标；
- operation router；
- displacement-aware surrogate；
- 旧论文结果表或旧 target outcome 作为本项目的选择信号。

当前目录尚不是 Git 仓库。开始实现前应先建立独立 Git repository/experiment branch，并将来源精确锚定到
commit，而不是从有未提交改动的 worktree 直接复制。

## 9. 文献边界

- FLASH 已研究固定历史采样启发式的限制并提出可学习采样，但并未因此自动证明 boundary-crossing
  会造成历史依赖路径与预测解耦的离散切换。
- MemExplainer 通过 topology/memory backtracking 追踪历史贡献，但 relevance 与 replay deletion effect
  的差异本身不能证明补偿。
- Feature-induced Information Flow 已关注长程信息流和事件交互，因此 reactivation 必须进一步证明可重复的
  trigger mechanism。
- NEU 针对事件间 memory staleness 与连续演化；它和“后续离散更新补偿被删除事件”是不同问题。
- ST-TGExplainer 区分 stability/transition patterns；本项目不应把这一已知划分重新命名为新现象。

详细来源见 `SOURCES.md`。

## 10. Pilot 结束时只允许四种结论

1. **Go-H1**：存在跨数据复现的 sampling-gated dependency switching，进入机制条件刻画；
2. **Go-H2**：H1 未过，但 replay identity 和可定位补偿通过，进入 memory study；
3. **Refine**：现象存在但主要混杂来自 multi-hop、tie-breaking 或 frozen-memory semantics，先修正定义；
4. **Stop**：只有 explainer 随机性、普通 prediction sensitivity 或无机制的 score mismatch。

最重要的成功标准不是“找到显著差异”，而是能回答：差异在什么条件下出现、由哪条历史信息路径产生、
用哪一个干预可以让它消失。
