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

## 2026-10-14: TGAT-only Why path dissection

- 根据用户优先级，仅研究 TGAT Why。澄清旧 `root_query` patch 同时修改 projected Q、
  attention residual 与 merger root input；新增独立 hook，将这三条路径与 candidate K/V 分开。
- 在新路径结果生成前冻结执行协议；同时披露已经检查过旧 2×2 raw profiles 的交互量，
  不将这部分再分析冒称预注册，也不将已看过的 targets 当作 untouched holdout。
- Wikipedia/Reddit 各 100 cases、原 joint-path 的 18-event non-boundary/no-backfill panel
  完成。Value-only 距离减少 0.05048/0.03647，正向 88/85；Key-only 与 projected-Q-only
  总体区间均跨零。Root bypasses 有恢复信号；所有路径联合重建旧 joint，均 99/100 正向。
- Raw factorial interaction 沿自然响应变化的投影正负混合，不支持统一正 synergy 的解释。
- 增加 normalized-mean 解析示例，展示等幅 crossing 下保留事件 excess=0.75 可以来自普通
  归一化聚合；这不是新 TGAT 数据，也不能代替实际模型的 renormalization-path intervention。
- 38/38 回归检查通过；200-case 三组 fresh reconstruction 与 native/self-patch 最大误差为零。
  旧文件对照最大 drift 5.25e-6/3.93e-6，在预定 1e-5 范围内；没有修订数值 bounds。
- 内部算术审计重算 NL1/raw L1、bootstrap、factorial 恒等式并验证输入/源码归档 hashes。
  6 个 smoke cases 全字段重复。Slurm 26000 COMPLETED，单 CPU 9:02。
- 当前 Why 定位到 Value 与 root-state 融合等充分恢复通道，保留唯一性、自然必要性及事前
  强弱预测的缺口。细节见 `TGAT_WHY_PATHS_REPORT.md`。

## 2026-10-14: prospective TGAT history-property prediction

- 在提取 predictor 前冻结单一候选：跨界前、按 departing attention 加权的 incoming/departing
  lower-history Value message contrast；方向固定为 contrast 越大、重组越强。另设 raw-edge、
  root-lag、full-token 与 attention comparison scores，无后验特征或方向搜索。
- 旧 Wikipedia/Reddit 各 100 cases 作 development；排除所有已有 selection manifests 的 contexts
  和 targets，按原 structure-only hash 顺序分别选择全新 100 contexts。所有新 scores、组阈值及
  ridge predictions 在任何新 deletion outcomes 前锁定。旧 Wikipedia 单独拟合两个固定 ridge。
- 完整 non-boundary/no-backfill 面板，保留两个等幅时间 controls：新 Wiki rho=0.5206，CI
  [0.3497,0.6655]；Reddit rho=0.4160，CI [0.2245,0.5862]。高/低 score groups 的 outcome
  中位数为 0.1970/0.0762 与 0.1773/0.1096；均通过预先规定的预测 continuation gate。
- Full-token contrast rho=0.4941/0.4841；加入 history 的 MAE 改善为 0.00233/-0.00004，
  两个 paired 95% 区间均跨零。因此有事前预测候选，但未建立超出普通 replacement 的额外价值。
- Raw L1 及 intersection-retained sensitivity 均保留正相关。41/41 regression checks 通过；
  4 个 smoke cases 精确重复；400 feature rows、200 raw outcome profiles、源码/输入 hashes、
  selection 排除、prediction lock 顺序与 bootstrap 经独立算术脚本复核。
- Slurm 26002 COMPLETED，19:29，单计算线程，峰值约 2.07 GiB；无 TGAT 训练、TGN 实验
  或 vendor 修改。报告 `TGAT_HISTORY_PREDICTION_REPORT.md`，保留全部 raw artifacts 与图。

## 2026-10-14: matched-magnitude historical organization intervention

- 冻结 `PREREG_TGAT_ORGANIZATION_MATCH.md`；在前轮已有 100+100 contexts 上，按 baseline
  input geometry 选择 time-only rebinding。三种 Value/Key gap norms 都匹配≤2%，不按 outcome
  选择。合格 Wiki 70/100、Reddit 81/100，未放宽 caliper；锁定 permutations 和 safe panels。
- 使用 retained-root event 面板，排除所有 treated/departing lower packet events；自然 TGAT
  no-backfill deletion 与 frozen-message replay 同事件、同 decoder、同 baseline 输入对照。
- Full raw organization×crossing effect median 0.00710/0.00583 logit/readout；>0.01 为
  24/70、17/81。未通过预设 median≥.01 且≥60% cases>.01 的 organization-strength gate。
- Frozen effect median 0.00611/0.00408；paired full−frozen 为 0.00075/0.00096，虽 CI
  下界为正但低于预设 .005，因此 replicated amplification gate 未通过。
- Full/frozen eventwise interaction vectors仍有差异：其 control-adjusted residual norm
  median 0.00455/0.00330，描述性 CI 均下界>0。这是路径调制读数，不替代 gate 或改称正协同。
- Joint-null、inverse-equivalence、untouched top inputs、packet invariance 和 replay native
  identity gates 通过；45/45 检查、4 smoke 重复、matching/source/input/archive/算术审计完成。
- 26007 在任何新 behavioral output 前因 NumPy ID JSON 转换失败；只修复序列化，保留失败
  archive/logs。26008 COMPLETED，6:34，单计算线程、约 2.02 GiB，无训练或 vendor 变更。
- 结果限定于 input-selected、近似 norm-matched 的 activation-level 组织干预。保留 signed
  raw profiles/interaction vectors；不声称自然可达性、方向预测或 temporal-specific novelty。

## 2026-10-14: signed historical-path direction and directed intervention

- 按用户授权完成一个固定候选的 bounded experiment；冻结协议、idea card/spec 和计算预算。
  原 TGAT 两数据集 checkpoints，K10，两层；不训练或修改 vendor/TGN。
- Wikipedia/Reddit 各 20 已看过的 development +100 新 query contexts；排除旧 context/target
  318/349、200/200。Readout 为 crossing 两侧保留 root events 与 A/X 祖先之并集，排除 A/X；
  新案例 2332/2189 个 readouts，9–37/15–37 per case，不与旧 full/safe panel 混用。
- Predictor 是既有一阶 Jacobian 计算：top-only frozen deletion 加各 root/Key/Value 路径的
  梯度×局部一层状态差。使用 inside AND outside baseline 与局部 masks，不是 raw-history
  或 outside-only predictor。所有 features/对象/候选干预先于新 full-query outcomes 锁定。
- 历史 residual R meaningful≥.01 的方向准确率为88.9%[87.1,90.6]/89.8%[88.2,91.5]，
  两边100 contexts都有 meaningful events。相对方向随机化对照的 MAE 改善区间下界>0，
  自然方向 gate 两边通过。完整 C 方向91.2%/93.6%，绝对重要性变化88.7%/91.4%。
- Value-only 预测 R 仅65.1%/35.3%，root+Key 为68.8%/81.8%，联合较好。该删除保留 B 的
  预测实验不是旧 candidate-Value transplantation 恢复量，不解释成因果贡献比例。
- 匹配三种 replacement norm≤2% 的 event–lag rebinding 合格88/98，事前预测反转43/42。
  实际对应反转仅10/43、10/42，两边均未过定向 gate；覆盖足够，不能称低样本未定。
  所有 matched 中 meaningful shift 的方向50/58、52/59正确，仍不能保证跨零反转。
- Outcome 后描述性时间 control 汇总：R crossing mean-abs norm median .03968/.03914，
  casewise control-adjusted median .03412/.03371；两边100/100正。Flip失败分类也是事后
  描述，不用于修改 forecasts、门槛或样本，不声明已解释其失败原因。
- 51/51 检查、4 smoke 精确重复；native baseline error0，exact local recomposition error
  ≤3.34e−6，coherent joint-null≤1.91e−6。Exact recomposition为identity而非forecast。
  独立审计验证65个归档文件/输入hashes、term sums、selection、locks、cluster CI、
  clamps、controls、反转与固定 gates。Slurm26024 COMPLETED，16:30，约2.12GiB，单线程。
- 无失败主运行；完整保存raw profiles/选定反转失败/source archives。计算近似已验证，但
  简洁历史发生条件、可靠定向控制和 Recent-K×多层 history 特有新颖性仍未建立。见
  `TGAT_PATH_DIRECTION_REPORT.md`。

## 2026-10-15: aggressive gate×clock falsification and finite reversal oracle

- 研究者批准三步方案后，先于新off-diagonal结果冻结协议、唯一fanout条件及条件式新案例
  规则。复用path-direction的100+100既有contexts，明确这是exploratory follow-up。
- 强制旧/新root samples × 原4等幅times，所有递归depth的query-root窗口一致，其余
  native sampling不改。每格测full与删除时lower-state-frozen的同B、no-backfill读数。
  固定面板跨8格保留并排除A/X；Wiki2331、Reddit2189 readouts。
- 自然C与固定时间admission G的完整向量cosine median=.9911/.9946，NL1=.06895/.05431。
  递归gate×clock交互减time controls后，median=−.000089[−.000362,.000367] /
  −.000083[−.000309,.000107]，>.01仅13/100、2/100；两组强特有效应gate均失败。
- 不将无control扣除的非零I、自然large recursive residual或cosine=.99解释成特殊机制/
  99%因果贡献。强机制主张停止推进，不声称严格等价或所有时间机制不存在。
- Oracle冻结最多64候选池，沿用原input prefilter和native两时点≤2%norm calipers，
  Wiki2102、Reddit3111个合格candidate/query pairs。Exact local recomposition为outcome
  计算，并以native full masked query校验；不是forecast或新explainer。
- 原预测反转43/42例：原锁定成功10/10；同B旧候选oracle10/12；任意B旧候选28/18；
  完整池任意B30/21。全部100例中完整池机会35/25，均存在control-qualified反转。
  保留原中性、符号错、无可用候选12/2与所有失败，不把oracle能力称预测成功率。
- Stage C按既定规则跳过：SKIP_STRONG_INTERACTION_GATE_FAILED，无新100+100 outcomes，
  无feature/阈值/方向救援搜索。固定retained-packet fanout非零0/8，也缺少预定split覆盖。
- 58/58回归检查、8个smoke逐字段重复；baseline及自然diagonal masked误差0，全部数值
  identities符合原bounds。独立脚本核对source/assets/70或71个archive files、锁定顺序、
  raw factorial vectors、query bootstrap、fixed gates及全部oracle candidate/event算术。
- 四个单线程jobs26350–26353均COMPLETED，分别5:08/5:56/7:35/10:01，峰值≤2.27GiB；
  无失败科学运行、训练、vendor变更或TGN实验。独立后处理显式序列化NumPy scalars，
  不修改已冻结模型计算或科学定义。旧结果/source archives保持不变。
- 报告与图见`TGAT_GATE_CLOCK_REPORT.md`、`TGAT_GATE_CLOCK.{png,pdf}`、
  `TGAT_REVERSAL_ORACLE.{png,pdf}`。结论是更强时间特有效应主张未获支持，原采样重组
  行为和一般多路径依赖证据保留，不自动升级为新模型泛化或文献新颖性结论。

## 2026-10-15: exact physical-history cancellation and new-query replication

- 研究者批准新claim测试；这不是重启temporal-specificity路线。冻结全部8个R/K/V subsets
  与一个input-selected stable physical-packet p/其补集；K/V不计两个物理copies。所有
  干预只作用于B删除诱发状态变化，同context unmasked prediction完全不变。
- 合格抵消要求物理复用≥2、两侧间接效应异号且各|e|≥.01、recursive和完整signed
  deletion的绝对幅度blocking gain都≥.01。p由local-state-change norm选定，未看top
  masked score/gradient/outcome；不按结果换路径。保留nonlinear J与所有失败。
- 旧100+100 development：425/1907、248/955 eligible readouts合格；94/76 queries
  至少1个，query-weighted rate22.6%/25.5%。Existence/prevalence gates均过。
  同timestamp换邻居后，80/52 queries的抵消状态及gain发生规定幅度变化。
- 按协议进入新100+100。排除所有旧context/target，Wiki418/449、Reddit300/300；
  保留无eligible病例1/4，不换样。两数据集features、focal packets、scores与fitted
  predictions先于任何新route outcomes全局锁定。
- 新样本471/1826、283/1147合格，95/76 queries至少1个；eligible query-weighted
  rate26.6%[23.5,29.7]/24.0%[20.0,28.1]。Existence与prevalence均复现；
  固定时间admission在70/57 queries调制抵消。比例不是所有stream events或因果份额。
- 唯一预定When（更大surrounding-history Jaccard overlap、更易抵消）失败。旧数据两个
  case-weighted固定logistic诊断拟合后overlap系数−.1292；未反转方向。新正向AUC
  .43784/.46619；在路径数、pair频率、local-change budgets控制上加overlap，Brier
  改善.000380/.000168，95%区间均跨零。不改称反方向条件成功或宣称可靠When。
- All8 projection effects和physical p/complement都用exact trained model计算，非一阶
  gradient近似。新physical positives中437/471、273/283符合描述性近additive tag；
  单一physical packet的projection抵消4/421、12/1101单列，不作为physical reuse证明。
- Native full/frozen endpoints校验全部readouts；固定first3事件/context校验全部8+2
  clamp干预。另在每个新positive query的首个positive做native重验95/76例，误差均
  ≤1.91e−6；该结果后验证不改任何label、样本、门槛或选择，不作为预测成功。
- 64 development/67 new-stage回归检查、8 smoke逐字段重复、两个内部独立audit通过。
  校验CSV pair频率、physical结构、route算术、classifier2000步拟合、locked predictions、
  query-bootstrap/rank AUC/Brier与source/asset/archive hashes。无numeric bound修改。
- Jobs26354–26357均COMPLETED，2:44/3:01/7:18/7:46，单计算线程，峰值≤2.12GiB。
  无失败科学运行、TGAT训练、vendor修改或TGN实验；仅按协议拟合两小型诊断classifier。
- 支持的claim是TGAT中reused packets的条件计算效应可互相抵消且受context调制。
  Hybrid可能off-manifold；不证明自然图可达性、唯一必要性、所有GNN泛化或研究新颖性。
  报告`TGAT_EXACT_CANCELLATION_REPORT.md`，全部旧/新positive与negative artifacts保留。


## 2026-10-15: top attention versus Value/root channels of exact cancellation

- 用户批准三组实验；因原TGAT包含root residual/merger，事前扩为可审计W/V/R全部8格，
  不遗漏root bypass或将Query与bypass混算。原模型与科学源文件不改，新模块独立。
- 复用上一轮新100+100为development，再选context/target排除的新100+100复核。
  全部两sets/数据集先全局lock，source/assets归档；同retained面板、固定p、同outside
  时间旧/新root名单、no-backfill。未按channel outcomes选样或换p。
- wikipedia: fixed-attention保留68.2% [61.8,74.2]、attention-only保留23.0% [17.5,28.7]；reddit: fixed-attention保留62.3% [53.8,70.9]、attention-only保留15.4% [9.8,21.5]。
- 预定existence gates跨四组：attention_only=True, fixed_attention=True, root_only=True, value_only=True；substantial fixed-attention retention=
  True。未把失败gate改名救援。
- 同时保存single/pair/triple WVR交互与physical-path nonlinear J；分母为query-weighted
  eligible-readouts或原full positives，各自明确，未解释为因果贡献份额。
- 71项检查、四组smoke2完整重复；所有full readouts均对native masked model重验，
  旧set full physical records精确重现；first3/p/c/all8cells/context的native hooks独立验证。
  独立audit代数、source/archive/asset hashes、完整新选样与query-bootstrap/gates PASS。
- 两个preparation jobs26358/26359和四个outcome jobs26360–26363，单线程CPU；
  无训练、diagnostic fitting、vendor改动或TGN实验。范围只含顶层，底层attention仍变化。
- 报告TGAT_CANCELLATION_CHANNELS_REPORT.md及PNG/PDF，旧overlap条件与时间特有机制
  继续标记失败，When及novelty未建立。


## 2026-10-15: downstream statistics/gate clamps and exact affine survival

- 用户要求全部运行，事前冻结L/M/D全部8子集及正常/固定顶层attention2条件；相同400
  既有queries、B面板、p/补集、outside旧/forced新context、no-backfill不变。明确不是新增
  cohort；新干预结果出炉前锁定新源码/协议/模型assets和旧读数，未搜索新样本。
- wikipedia在fixed-top-attention下再固定L/M/D，原fixed-attention抵消的同方向保留率85.6% [80.9,89.9]；reddit在fixed-top-attention下再固定L/M/D，原fixed-attention抵消的同方向保留率85.5% [79.4,91.0]。
- 跨全部两datasets/两cohorts预设gate：dynamic_attention: 全固定substantial gate=True, 单独固定层的required gates={'freeze_ln': False, 'freeze_merger_relu': False, 'freeze_decoder_relu': False}；fixed_attention: 全固定substantial gate=True, 单独固定层的required gates={'freeze_ln': False, 'freeze_merger_relu': False, 'freeze_decoder_relu': False}。未将失败或反向结果更名为成功。
- Oriented retention要求资格和p/c符号同向，不把新生成或反向抵消算保留。按query
  bootstrap10000次，记录每cell的label-only retention、created cases、raw signed effects、
  physical J、gate-flip/LN响应与freeze-factorial有限差分，不称因果贡献百分比。
- Fixed-attention+LMD必须精确仿射、physical boundary changes可加，逐事件投影/加法
  校验<=1e-5。额外native捕获解析矩阵连乘（不调用新replay/autograd）验证
  772个readout/mode，误差2.32e-06。
- 75项tests通过、4组smoke2完整重复、全事件旧baseline及nativefull重验、first3全16cells
  native hooks和独立raw/provenance/bootstrap/gate审计PASS。测试API typo在pre-lock修正，
  失败日志保留；无结果后科学源码或bound修改，无训练/vendor/TGN/classifier变更。
- Jobs26364–26367单线程CPU。报告TGAT_CANCELLATION_NONLINEARITY_REPORT.md及PNG/PDF。
  作用域是条件hybrid机制，未解释训练为何形成此方向，未建立When、新颖性或跨架构结论。

- 本轮解释性澄清：间接/完整blocking-gain为两个独立max，最优阻断组可以不同；
  不额外声称同一组同时实现两个gain，所有旧定义/labels/source保持不变。


## 2026-10-15: shared-hidden history/readout direction factorial

- 用户批准后冻结四格方向统一、primary p与一个input-only备用方向；保持每条delta/a norm，
  主p作用不变。沿用全部400既有queries、B/p/no-backfill及fixed-clock两个contexts，
  作用域为固定top attention+LMD的affine surrogate，不称新cohort/原网络全局线性。
- wikipedia: 统一历史方向保留58.9% [51.9,65.9]、统一读出方向保留28.5% [22.3,35.2]；reddit: 统一历史方向保留58.5% [49.2,67.8]、统一读出方向保留36.3% [27.0,46.1]。异号保留（无幅度阈值）为64.0%/63.3% vs32.6%/43.4%。
  两数据集/旧新sets和备用方向下paired ordering一致，比例随来源变化，主gate不靠备用救援。
- 存在性和强readout-only persistence gate通过；strong history-only persistence失败；
  focal干预下readout-direction dependence通过，history-direction dependence失败。
  两方向同时统一后的零抵消只是代数sanity，不作新机制/非线性交互证据。
- 保存全部53392对packet向量与explicit索引，独立audit重算112800个方向cell、norm/
  labels/retention/来源覆盖/bootstrap/gates/全部source/archive hashes。81tests通过；
  first3×两方向×4cells×p/c/all/context native验证，smoke2及向量prefix完全重复。
- 独立common-hidden autograd核对1418系数/386读数，最大误差8.91e-08、
  delta误差0。Householder等价activation实现与effective-readout干预的区别明确披露。
- 仅审计代码修正JSON字典顺序检查并缓存NPZ解压，原helper/修正记录保留；未修改科学
  source、数据、labels、门槛、选择或数值bounds。4个科学jobs26368–26371全部成功，
  单线程CPU2:34–2:35；未有模型训练、vendor变更或TGN实验。
- 结论限于不同路径读出差异可使同方向历史变化投到分数两侧，历史方向差异也支持子集。
  不解释训练原因、When预测、temporal特有机制或新颖性。报告TGAT_CANCELLATION_GEOMETRY_REPORT.md。

## 2026-10-15: prospective endpoint-reuse balance condition

One fixed positive structural candidate after failed overlap; new100+100 contexts,
same exact nonlinear label/control/focal procedure. Result:未通过两数据集预定条件门槛; score
AUROC=0.6701/0.6403. Original mechanism
replication is separate. No score reversal, feature search or training.84 checks
and independent fit/label/membership/statistical audit pass. See
[report](TGAT_CANCELLATION_BALANCE_REPORT.md).

## 2026-10-15: balance sampler-intervention feasibility

Fixed real-visible-event two-endpoint swaps, same total reuse/focal/B/direct mask;
five2% T/C magnitude calipers. Structural coverage=34/14
of100 per set; matched coverage=11/5, gate>=30 BOTH.
Decision:NOT_RUN_FEASIBILITY_FAILED. A bounded design result, not a negative causal
effect or mechanism refutation. No pool/caliper expansion or synthetic rescue.
89 checks and independent structural/matching/native spot audit pass. See
[report](TGAT_BALANCE_INTERVENTION_REPORT.md).

## 2026-10-15: prospectively recruited balance-intervention subpopulation

Same fixed sampler/caliper rules, new contexts/targets:390/1500 screened,
31/46 admitted. All pairs locked before effects. Nonlinear primary FAIL:
.1290 [0,.2903] / -.0652 [-.2174,.0870]. Separately frozen affine common-readout
secondary PASS: paired contrast loss .1428 [.0221,.2596] / .2356 [.1297,.3397].
The latter supports readout-direction dependence in this manipulable subset;
it does not rescue the nonlinear gate or explain learning.92 regression checks,
178 native descriptor checks and independent ledger/effect/statistical audit pass.
Prior coverage/prediction failures preserved. [Report](TGAT_BALANCE_SUPPORT_REPORT.md).

## 2026-10-15: local-history coherence prediction and nonlinear rotations

One fixed positive score motivated only by old-development role geometry. First100
outcome-unseen unmatched screened queries per dataset, complete feature/model/
rotation lock before labels. Prediction FAIL:raw AUC.6875/.6395 and incremental
Brier intervals both include0. Independent nonlinear rotation gate PASS on both:
67/34 defined queries, high/low qualification26/8 and15/5; paired contrasts
.2687 [.1493,.3881] / .2941 [.0882,.5000]. Packet norms/intra-endpoint geometry,
membership/direct mask/baseline fixed, native top computation replayed. This is
positive computational intervention evidence, not natural-history predictability
or training-origin explanation.92+4 checks and independent400-query feature/
refit/label/statistic plus101-case native rotation audit pass. Original frozen
audit's batch-shape replay error is disclosed with preserved failure log and
corrected audit; no experiment, raw outcome, tolerance or gate amendment.
[Report](TGAT_HISTORY_COHERENCE_REPORT.md).

## 2026-10-15: paired early-training origin and When boundaries

Six paired real/shuffled-supervision trajectories,3 seeds per dataset,1024 updates,
fixed0/1/8/64/256/1024 snapshots and32 membership-only selected cases/dataset.
Shared exact initial states, inputs/negatives and per-step dropout; frozen global
split/schedule/source/asset/probe lock before execution. Results: 反向读出比例稳定增加=FAIL；相对初始化R增加>=.20=FAIL；完整非线性强抵消增加=PASS；最终方向干预=PASS.
No gate rescues another; all init/null/seed results retained.98 checks,72 checkpoint
and independent raw role/label/performance/native replay audit pass. This is a
bounded early-training objective intervention, not original-checkpoint provenance
recovery or convergence/unique-cause/novelty evidence. Pre-mechanism GPU scheduling
deviation uses smaller same-generation MIGs for unstarted pairs, documented with
cancelled pending accounting and matched within-pair hardware. Prior experiments
preserved. [Report](TGAT_TRAINING_ORIGIN_REPORT.md).
# 2026-10-15: saved-state direction/magnitude/history follow-up

Candidate-only finite intervention study, no additional training. Same32 old
probes/Bs/focals, both datasets, three seeds, I/N/S states and two reference
contrasts. Existing endpoint summaries were already seen; new intervention
outputs were frozen separately, not a fresh cohort confirmation.

Three-factor conditional u/n/d attribution: stable direction-to-normalized-C
FAIL; magnitude-to-strong-recursive-rate PASS; d-to-C FAIL. All-order Shapley
contributions retained, no attribution-order selection. Full nonlinear3x3
interface/top-module swaps: interface-to-exact-qualified PASS; upper-to-qualified
overall FAIL (Reddit seed101 I->N negative), although S->N separately PASS.
Both module-to-C_native overall gates FAIL. No result rescues a previous gate.

Wikipedia exact-qualified rises7.29%->31.25% while C_native falls.2479->.2152;
thus functional threshold crossings do not establish stronger normalized
cancellation. Norm effects include global and relative packet allocation;
conditional factors are not independent network parameters. Full interface
includes upper time/edge features and is broader than conditional d. Two levels
must not be combined into a unique causal training mediation account.

Six dedicated+92 regression checks; independent3072 factor/1728 native hybrid
cell recomputations,8640 native logits plus540 fresh native replays,576 original
diagonals. Frozen tolerances unchanged; all pass. Prior five complete bundles
preserved. See [report](TGAT_TRAINING_FACTORS_REPORT.md).
# 2026-10-17: calibrated signed-interaction pair explainer candidate

Researcher changed application goal to explainer development. On isolated
`exp/tgat-signed-explainer` branch, preserved previous TGAT mechanism evidence,
released checkpoints and data. Candidate-only frozen six-event pair search on
40 QIEA-TGX public target-list positives per Wikipedia/Reddit. New selection
files were sealed before 1,200 native pair outcomes. Single-event native calls
are identical for method/control; candidate adds model-derived first-layer
response/top-layer interaction. No trained explainer weights.

Pair-logit MAE improves on all40 queries in each dataset, full two-dataset
bootstrap gate PASS. Counterfactual selected-pair probability-gain gate PASS
both datasets; factual selected-pair error gate FAIL due Wikipedia. Most queries
select the same pair; Wikipedia counterfactual mean is sensitive to one large
gain. No cross-method SOTA, TGNN-general, larger-graph or causal-world claim.
Full source/target/asset lock, 4 synthetic checks, 80-query/1200-pair independent
arithmetic audit, 60 fresh native replays and320 selection checks PASS.
See [report](TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md).

# 2026-10-17: disjoint eligible-target validation of signed-pair explainer

Original all60-per-dataset validation failed input feasibility before selections or
pair outcomes: Wikipedia target17069 has fewer than six distinct one-hop historical
events. Preserved failure and opened a separately locked eligible-target protocol,
with no replacement: Wikipedia59/60, Reddit60/60. Frozen pilot method, gates,
budget and bootstrap seed were unchanged. Both selection files sealed before
1,785 native pair evaluations. Pair-logit MAE and counterfactual selected-pair
probability-gain gates PASS both datasets. Factual gate FAIL because Wikipedia
query-bootstrap lower bound is negative. Reddit flip rate remains20%; Wikipedia
counterfactual gain has a large influential case. Independent119-query/1,785-pair
audit,60 fresh native replays and476 selection checks PASS. This is conditional
validation, not completion of the failed all60 protocol or an external SOTA
comparison. See [report](TGAT_SIGNED_PAIR_VALIDATION_REPORT.md).


# 2026-10-18: prospective cancellation context diagnostic, gate NOT MET

User approved a mechanism-first diagnostic utility experiment. Frozen TGAT,
40 development and 60 preselected confirmation queries per dataset; baseline
physical cancellation predicts change of an event's native deletion effect
under three other-event masks. Original unretimed history, post-recent-K mask,
no backfill. This is influence sensitivity, not error/robustness/fidelity.

After a pre-outcome structural selection amendment documented in attempt0/,
Wikipedia60 and Reddit59 eligible confirmation queries yield1,383 event/query
pairs. Ridge/ExtraTrees add opposing sign and normalized released magnitude to
strong path-amplitude controls. MSE reductions: Wiki -0.04%/-0.41%, Reddit
+0.54%/-0.22%. All four paired query-bootstrap95% intervals include zero;
predeclared replicated gate NOT MET. No tuning or new candidates followed.

All global prediction locks, native identities, independent replay and arithmetic
checks PASS. Scientific negative evidence is retained separately from engineering
success. [Report](context_diagnostic_v1/REPORT.md). No new model training.

## 2026-10-16: why query-path / decoder diagnostic

- 用户明确选择补 why；新输出前冻结 `PREREG_WHY_QUERY_PATHS.md`，限定各数据集前
  20 个既有 full-panel 案例，不训练、不扩展 TGN。
- 新增离线顶层 replay，拆开 projected query routing、pre-LayerNorm query residual、
  merger root-state skip，并核对既有完整 query patch。模型/vendor 未修改。
- Merger skip 的 raw L1 restoration 两组区间均为正；routing-only 两组区间均跨零。
  Residual/skip 相对 routing 的 paired advantage 未在 Reddit 达到冻结标准，故单一路径
  跨 setting 优胜为 inconclusive。保留所有负向恢复。
- Packet+query 在两组均 20/20 恢复；signed effect factorial 非加性。固定共同 affine
  decoder 后仍有重组，逐例 L1 ratio 中位数 0.60091/0.52647；residual ratio 约 0.683，
  不解释为可加百分比，也不忽略 decoder。
- 5,075 event masks；最大数值 identity error 9.54e-7，预定容差 1e-5；39/39 回归检查、
  算术复核和 smoke payload 精确重复通过。保留完整结果、源文件快照和 hashes。
- 这是计算路径机制约束；没有声称自然必要性、唯一机制、发生条件已解决或 explainer
  创新已建立。下一项为 affine packet×query factorial 与层级通路定位。

### Same-day explicit follow-up: affine packet × query factorial

- 第一轮输出后，另行冻结 `PREREG_WHY_AFFINE_FACTORIAL.md`；在相同 40 例执行一次
  后续 pass，没有增加独立样本或改写第一轮 endpoints。
- 固定 affine final decoder 下，interaction L1 中位数 Wikipedia 0.12038、Reddit
  0.52648；两组均 20/20 超过预定 1e-4 floor。支持至少部分 packet/query 非加性
  在顶层 root module 内形成，最终 decoder 不是全部来源。
- 自然 replay/self-null 及第一轮对应 effects/factorial 复核最大误差均为零；独立
  算术、bootstrap 与 gate 重算通过。保留独立结果、源码/protocol 快照和测试日志。
- Decoder 对交互的调制仍明显；没有宣称 softmax/LayerNorm/merger 中某项主导，
  没有用范数比例作贡献百分比。下一项为顶层内部定位与自然可达发生条件。
