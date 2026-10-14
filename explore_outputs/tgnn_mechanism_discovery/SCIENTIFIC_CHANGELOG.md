# Scientific changelog

## 2026-10-13: candidate plan created

- 将目标从 explainer failure discovery 改为 TGNN historical-information mechanism discovery。
- 将 Sampling Cliff 收紧为 Sampling-gated Historical Dependency Switching。
- 将 Explanation–Prediction Decoupling 从独立项目降为 H1/H2 的观测表型。
- 将 Memory Compensation 收紧为需要 replay identity、状态恢复轨迹和 compensator ablation 的机制假设。
- 将 Temporal Memory Dominance 归入 memory factorial decomposition。
- 暂缓 Historical Influence Reactivation，只保留 controlled synthetic trigger test。
- 只授权计划和只读仓库审计；未运行模型实验、未修改旧项目、未提出 novelty 或性能结论。

## 2026-10-13: Sampling Cliff minimal pilot implemented

- 在独立分支 `exp/sampling-cliff-pilot` 迁入最小 frozen TGAT、Wikipedia 数据和 checkpoint。
- 没有复制旧搜索器或新建 explainer；为本机制实验在 QIEA recent-K 语义上实现独立的
  causal history-intervention overlay。Operation-Aware Explanation 不属于本项目的研究主张。
- 修复了两个会破坏机制实验的旧语义：oldest-K/off-by-one，以及 Top-k 后删除不回填。
- 实现同一真实事件的等幅 outside-control、boundary-crossing、inside-control 三个 paired contrasts。
- 实现两跳 occurrence/path tracing、logit readout 和 filter-before-Top-k deletion profile。
- 8 项 synthetic semantic tests 通过；no-op overlay 的真实 checkpoint logit error 为 0，trace exact match。
- Wikipedia smoke 得到 3 个有效 case，结果写入 `results/sampling_cliff_smoke.json`。
- 结果仅标记为 candidate evidence；没有进行 prevalence、显著性、第二数据集复现或 novelty 判断。
- 初次 smoke 审计发现两个 candidate/displaced 平行边案例会在两个端点同时跨界；废弃这两个结果，
  新增另一端点 interval guard 后重新生成 3 个干净 case。
- 修正后一个强 dependency/prediction switch、一个中等 switch，以及一个 path-change 大但 direct
  dependency-change 较弱的案例；因此后续必须区分 path switching 与 functional dependency switching。

## 2026-10-13: preregistered Wikipedia Batch-100

- 修复 smoke selection 的时间偏差和 source-side 优先：扫描完整 test frame，使用 SHA256 选择 side、
  target，并限制每个 context node 一个案例。
- 在 prediction 运行前冻结 100-case selection manifest；hash 为 `493414...005`。
- profile panel 从 8 扩到 20 events，并强制包含 retimed/displaced boundary pair；全部 100 cases 运行。
- 加入 profile baseline identity、RBO@10、连续 contrast、bootstrap CI 和预注册 continuation gate。
- Primary dependency-switch gate 通过：median excess 0.2172，95% CI [0.1670, 0.2855]。
- 严格 decoupling candidate 只有 1/100，因此否定其作为普遍主现象。
- Post-hoc 排除 boundary pair 后，non-boundary excess median 仍为 0.1870；但 occurrence difference
  与该 excess 的 Spearman rho 只有 0.074，不支持简单 multi-hop amplification claim。

## 2026-10-13: mechanism localization and fixed-window control

- 按完整 structural occurrence multiset 将 non-boundary panel events 分为 path unchanged/changed。
- Path unchanged events 出现在 100/100 targets，且 target mean effect-change excess median 为 0.0780；
  path changed events 只出现在 58 targets，未显示更强变化。
- 识别 deletion-with-backfill footprint 混杂，因此增加 mask-after-Top-k、no-backfill 对照。
- 在前 20 个冻结 hash-selected cases 中，fixed-window non-boundary excess median 仍为 0.1132，
  20/20 为正；相同 cases 的 backfill median 为 0.2049。
- 当前解释收紧为 context-conditioned historical interaction + backfill amplification；尚未区分 attention、
  time encoding、feature content 或一般非线性聚合。

## 2026-10-13: top-layer root-attention component patching

- 使用可移除 PyTorch hooks 实现 top-layer root attention tracing/patching；未修改 vendored TGAT、
  checkpoint 或旧 Operation-Aware 项目。
- 加入 recorder identity、self-patch identity、两次 root-call、单次 side patch、event-ID slot mapping 和
  exact boundary swap gates；17 项测试通过，其中 attention test 验证跨 slot 的 event-ID 对齐与
  patched-weight `bmm` 重计算。
- 在前 20 个冻结案例逐 deletion condition 重新捕获匹配 donor，避免复用 baseline donor 的状态混杂。
- Candidate content patch 的 dependency-distance 绝对减少中位数为 0.0544，19/20 为正；root-lag time
  为 0.0005，区间跨 0；root query 为 0.0106，16/20 为正。
- Attention-only patch 按 event ID 对齐每个 head 的 P− weights，并用 P+ values 重新计算 aggregation；
  绝对减少中位数为 -0.0002，95% CI [-0.0053, 0.0086]，说明该顶层 hybrid weight-only patch
  单独不足以恢复；不排除 attention competition 或递归层 attention 的作用。
- Candidate content、time 与 root query 联合 patch 的绝对减少中位数为 0.1253，20/20 为正，辅助恢复
  比例中位数为 92.6%。
- 候选机制收紧为 Sampling-Gated Context Recomposition：candidate 的多跳内容表示与 root historical
  query 共同重组其他事件的条件作用；仍不声称完整递归 mediation、attention causality 或跨数据集普遍性。

## 2026-10-13: preregistered content split on Wikipedia Batch-100

- 在查看最初 20 cases 后、运行其余 80 cases 前，冻结 representation、raw edge 和 combined content
  三个 patch 及 continuation gate，记录于 `PREREG_CONTENT_SPLIT100.md`。
- 增加可审计的 patch-name filter，仅避免重复运行无关 ablations，不改变 target、panel、metric 或模型。
- Primary neighbor/subtree representation gate 通过：absolute distance reduction median 0.0660，bootstrap
  95% CI [0.0470, 0.0760]，88/100 targets 为正。
- Raw-edge-only median 为 0，45/100 为正；combined content median 为 0.0766，94/100 为正。
- Prediction-stable、source-root 与 destination-root slices 中 representation signal 均保留。
- 候选机制进一步定位到 candidate 的 lower-layer historical representation；仍需 subtree 内部分解和
  Reddit 独立复现。

## 2026-10-13: candidate subtree internal localization

- 增加两层 TGAT lower candidate-neighbor batch hook，并用 call-count、self-patch、donor-local reconstruction
  和 top-representation profile equivalence gates 验证定位。
- 发现 Wikipedia node feature matrix 全零；raw candidate node patch 因数据结构必然为零，不外推为一般规律。
- 在前 20 个冻结 cases 中，lower edge-only 与 time-only 的区间均跨 0；edge+time median reduction 为
  0.0266，edge+time+mask 与完整 history bundle 均为 0.0448、18/20 正向。
- Edge+time+mask 在所有 deletion profiles 上与完整 bundle 最大误差为 0，确认 representation 由 lower
  historical edge/time/valid-position packet 形成。
- 不将 hybrid component patches 的差异解释为 factorial interaction；下一步改用固定长度、内容和时间的
  受控诊断，并保留 Reddit 独立复现要求。

## 2026-10-13: preregistered subtree Batch-100 extension

- 应研究者要求扩大内部定位；在运行其余 80 cases 前冻结五个 variants 与 edge+time primary gate，记录于
  `PREREG_SUBTREE100.md`。
- Primary edge+time gate 通过：absolute reduction median 0.0436，bootstrap 95% CI
  [0.0262, 0.0614]，75/100 targets 为正。
- Edge-only 在扩大后稳定为正：median 0.0234，95% CI [0.0130, 0.0404]，71/100；time-only
  median -0.0010，区间跨 0，46/100。
- Edge+time+mask 与 full subtree 均为 median 0.0660、88/100 正向，profile 最大误差为 0；所有 identity、
  donor-local 和 top-representation reconstruction gates 通过。
- 内部结论保留为 lower historical edge/time/valid-position packet mediation；不将 component differences
  解释为 factorial interaction，下一步转向受控序列与 Reddit 复现。

## 2026-10-13: aggressive orthogonal follow-up launched

- 只读 failure mining 将 full-subtree intervention 分成 prediction/profile restoration 四象限：67 个双恢复、
  10 个仅 prediction 恢复、21 个仅 dependency profile 恢复、2 个都不恢复；两个连续恢复量的 Spearman
  相关仅 0.166。将其登记为 post-hoc `historical equifinality` 候选，而非已确认规律。
- 在查看新结果前冻结 `PREREG_EQUIFINALITY100.md`，启动 Wikipedia 全 100-case candidate content、time、
  root-query 联合路径干预。
- 审计并复制 Reddit frozen TGAT 所需的最小模型/数据资产；严格 checkpoint load、重复推理、事件索引与
  vendored source hash 均通过。未复制旧 explainer 或 Operation-Aware 逻辑。
- 从 Reddit test frame 的 100,868 个事件中，按纯结构条件找到 92,104 个有效目标与 5,353 个不同 context
  node；在查看任何 intervention outcome 前冻结 100-case SHA256 selection manifest（SHA256
  `9a91a0...615`）和 `PREREG_REDDIT100.md`，并启动完整 Batch-100。
- 新增 equal-count/full-K controlled subtree experiment：Edge x Time 2x2、raw deletion-effect interaction、
  safe panel、联合置换恒等式和 edge/inverse-time 代数等价 gate；没有修改 vendor。
- 21/21 结构回归测试通过。真实 checkpoint 单案例全部 gates 通过；最大 permutation 数值误差
  1.07e-6，因此在查看行为统计前将预注册数值容差固定为 2e-6，并启动 20-case panel。

## 2026-10-13: closure campaign completed

- Reddit 独立 Batch-100 复现 primary behavior：top-20 dependency excess median 0.2785，100/100
  positive；full receptive-field median 0.2373，100/100 positive。
- Reddit no-backfill fixed-window non-boundary excess median 0.1500，100/100 positive；因此效应不由
  boundary pair 或 deletion backfill 单独解释。
- Reddit full-panel first-20 packet patch median reduction 0.0660，bootstrap CI [0.0490,0.1036]，
  16/20 positive；Wikipedia 对应结果 0.0411、19/20。
- 受控 content-lag mismatch 在 Wikipedia 66/66 与 Reddit 98/100 cases 超过 amended 1e-5 numerical
  floor。原 2e-6 gate 各有一例未过；保留失败并透明记录 amendment。
- Joint candidate packet + root-query restoration 在 Wikipedia/Reddit 分别 median 0.1207/0.1465，
  均 99/100 positive；连续 prediction/dependency restoration Spearman 分别 0.310/0.549。
- matched-K 同 case 实验完成：K=5/10/20 median excess 0.2834/0.1973/0.1763，gate counts
  87/72/69；支持平均 dilution 与强 case heterogeneity，不支持纯单调 K 定律。
- 修正 equifinality 报告口径：protocol two-condition 与 post-result four-condition control-adjusted
  robustness 分开；67/10/21/2 restoration quadrants 不再当作 prevalence。
- TGN prospective holdout80 完成：76/80 material increments；median absolute 0.1648，CI
  [0.1340,0.2218]；26 compensation、37 amplification、12 reversal、5 neighborhood-null；两个
  preregistered gates 均通过。现象命名为 Memory–Neighborhood Interference。
- `closure_summary.json` 无缺失 artifact；最终结构回归测试 32/32 通过。

## 2026-10-14: matched TGN sampling-boundary replication

- 按用户选择，将当前主线聚焦于跨 TGAT/TGN 的同一种采样门控历史依赖重组，不扩展
  memory-interference endpoints。新增 `PREREG_TGN_BOUNDARY100.md`，在首次输出前固定
  100 个既有结构案例、no-backfill/non-boundary 主读数和原 median≥0.10 gate。
- 新增 TGN 实际递归 trace 模式、固定输入状态的缓存推理，以及 native 对照和逐调用
  mask-after-K 验证。没有修改外部 TGN 模型或旧 TGAT 默认 trace 语义。
- 100/100 matched cases 完成；事件面板与 TGAT 逐例完全一致。Primary median excess
  0.01234，CI [0.00192,0.04207]，72/100 positive：有信号，完整强度门槛未通过。
- Strictly-retained median 0.00707、69/100 positive；unchanged-path retained median
  0.00695、67/100 positive。保留 23 个 primary negatives 和 5 个 zeros；未改阈值或换样本。
- 35/35 regression checks 通过；400 natural-condition traces 与真实计算吻合；1,165,824
  mask contexts 通过；最大 identity error 为零；smoke 3 cases 全部精确复现。
- 独立算术脚本从 raw effects 重新验证结果和区间，并核对输入/源码 hashes。保存源码、
  配置及协议的精确归档和环境记录；Slurm 25999 COMPLETED，17:25。
- 结论为有限跨模型支持及强度迁移失败，未声称 TGNN 普遍规律或共同主导机制。
