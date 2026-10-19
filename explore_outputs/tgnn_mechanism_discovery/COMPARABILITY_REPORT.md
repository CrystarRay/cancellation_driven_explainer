# Comparability report

本目录已完成一个 candidate-only smoke pilot，但没有产生性能或普遍性结论。

计划冻结以下比较原则：

- 同一数据集内使用相同 checkpoint、target query、数据预处理和 inference configuration；
- Sampling 主实验固定 `K=10`，K sweep 只能作为后续 robustness，不能替代主结果；
- crossing 与 control 使用同一事件、端点、特征和时间移动幅度；
- TGN frozen-memory intervention 与 chronological replay 分开命名和报告；
- direct intervention profile 是主要历史依赖证据，stochastic explainer 是次要读数；
- Wikipedia 与 Reddit 分开报告，不把多个 perturbations/seeds 当成独立 targets；
- synthetic 与 real-data evidence 不做数值合并。

已知来源边界：旧 `LLM_Counterfactual_for_gnn` 工作区包含多个不一致的 TGAT sampler
实现。新实验选择冻结 checkpoint 对应的 QIEA recent-neighbor sampler，并通过实际 sampled-ID
trace 验证，不能从另一个 prefix-sampling 实现迁移 checkpoint 或结论。

旧项目中的 displacement-aware addition pilot 只证明较大 addition sets 经常改变 sampled context；它使用
20% exact-budget additions，且 TGN 是 frozen structural oracle。它不能作为本计划的 minimal boundary
crossing 或 chronological memory compensation 证据。

## 已执行 pilot 的可比性

- 模型、checkpoint、K=10、两层结构和数据在所有条件中完全冻结；
- crossing 和两个 controls 使用同一历史 event ID、端点和 feature，只改变 float32 timestamp；
- 三个 paired contrasts 的 timestamp 移动幅度严格相等；
- no-op overlay 与 native sampler 的 logit 和 trace identity gate 已通过；
- controls 的 sampled occurrence/path 在三个 smoke cases 中均完全不变；
- dependency profile 使用截断前删除和合法 backfill，与 QIEA 原生截断后 mask 明确区分；
- deterministic repeat 的数值 payload 完全一致。

尚未满足：足够 target 数、预注册排除规则的完整实现、第二数据集、target-level bootstrap、K robustness。
因此当前 JSON 只可用于确认 pipeline 和筛选假设，不可用于声称 Sampling Cliff 普遍存在。

## Batch-100 update

Wikipedia 已完成 100 个 distinct target/context cases、完整 profile panel 和 target-level summary。
当前 estimand 明确限制为 admissible context-node-diverse observed positive-event queries。Wilson 区间
是描述性区间，不外推为完整 event-generating process 的 iid 推断。

尚未完成第二数据集、K robustness、negative queries 或 mechanism-specific ablation。因而可以把
Sampling-gated Historical Dependency Switching 作为值得继续的候选现象，但仍不能声称跨数据集普遍性。

Fixed-window masking 是机制诊断对照，与 primary history deletion-with-backfill 不是同一 estimand。
前者固定已选 Top-k window 后产生 padding，回答 context-conditioned marginal response；后者从历史中
删除事件并合法回填，回答历史反事实。两类数值分开报告，不作方法性能比较。

## 2026-10-14: TGN boundary replication update

本节及 `TGN_BOUNDARY100_REPORT.md` 记录最新扩展；上文的 pilot/pending 状态为历史记录。
该轮和 TGAT fixed-window full-panel non-boundary diagnostic 使用相同 100 个 target/root/
candidate/displaced tuples，并在 100/100 案例使用完全相同的 event-ID 测量面板。Effect
符号统一为 baseline−masked，与旧 TGN memory replay 的效应符号分开。

TGN 使用自身 graph-attention recursion；TGAT lower source self-recursion 不被虚构到 TGN
trace 中。相同的 retiming/controls、mask-after-K/no-backfill 和 non-boundary readout 保持
测量口径一致。每个目标使用固定 baseline query state，所有干预共享该状态。

TGAT primary median 0.13440（100/100 positive）；TGN 0.01234，CI
[0.00192,0.04207]（72/100 positive）。TGN 未达到事先冻结的 median≥0.10 强度门槛。
严格保留事件结果同样较弱，不能用含 boundary pair 的更强结果替代 primary。

这是同一数据集、同一批结构案例上的模型设置比较；模型参数与状态也随模型改变，不能
解释为只改变架构的因果效应。没有建立第二个 TGN checkpoint/数据集或所有 TGNN 泛化。

## 2026-10-14: TGAT-only Why path follow-up

这轮只有 TGAT，Wikipedia/Reddit 各 100 个既有 cases。路径拆分使用旧 joint-path 的
18-event non-boundary/no-backfill 面板；与 full-panel crossing excess 分开报告。
主读数为 outside-reference profile NL1 的距离减少，不是时间 control-adjusted excess。

Candidate Key/Value 与 root 的 projected Q、attention residual、merger input 在同一
recipient/donor policy 下拆分。K+V、三条 root paths、全部五条路径，分别精确重建旧
content+time、root-state、joint 的 fresh-run 对照，避免改动多个通路后误称单一 query 机制。
Value-only 和 bypasses 保留 recipient attention 权重计算；代码测试与距离不变量复核通过。

全部 targets 已在先前研究中使用；这是探索性机制 follow-up。每个 mask 都重新捕获匹配
donor。恢复证据受 hybrid/off-manifold 与 direct top-root 范围限制，不证明自然必要性或
唯一性。旧 artifact 再分析、fresh path interventions 和解析 mean toy 分开保存与解释。
本轮没有进行 TGN 实验、训练、新模型泛化或 novelty claim。

## 2026-10-14: prospective history-property prediction

本轮预测 endpoint 回到完整感受野、non-boundary、mask-after-K/no-backfill 的 crossing NL1
减去最大等幅时间 control；它不是上轮 18-event 路径恢复量。Development labels 复用旧
full-panel fixed-window 文件；新 100+100 cases 的面板不设 cap，事件数范围为 22–161/53–213。

新 contexts/targets 与旧 selection manifests 和已有同数据集 case artifacts 无交集，所有预测
在新 outcomes 前锁定。但 datasets、原 checkpoint、test-frame 时间范围仍相同，历史事件及
其他端点可能共享；不等价于新模型、训练节点或未来时间泛化。Case bootstrap 为描述性区间。

主 score 只使用 outside forward、incoming 节点在 outside cutoff 的历史与现有 Value weights。
它量化表示差异，不隔离历史 count、内容/时间组织或共享祖先。对 raw edge、lag 和 full-token
使用相同注意力权重与同一 full-message 分母，保留 projected delta vector 的抵消。

History contrast 在两组新案例上通过预定预测 gate，但 full-token contrast 同样有预测性；
旧 Wiki 拟合的 baseline+history 相对 event/time/attention baseline 的 MAE 改善区间均跨零。
本轮没有干预历史组织、匹配 replacement 幅度或建立自然必要性；不声称 boundary×history
特有机制。见 `TGAT_HISTORY_PREDICTION_REPORT.md` 和独立 raw arithmetic audit。

## 2026-10-14: norm-matched organization follow-up

前轮 100+100 contexts 已看过 outcomes，本轮是 exploratory intervention，不是新 holdout。
仅对 X 的一个 lower attention branch 重排 time encodings；内容、lag multiset、count/mask、
当前 raw edge 与 root lag 固定。匹配 full Value、attention-weighted Value、Key gap norm≤2%，
选择最大方向变化的可用 permutation，因此不估计随机重排或自然历史的 prevalence。

安全面板是 crossing 两侧 root windows 都保留的事件，移除 boundary 与 A/X lower packet
事件；大小 9–19/11–19。它不是前轮完整感受野 non-boundary panel。本轮主量是 raw
organization×crossing vector 的 mean-abs norm 减时间 controls，单位 logit/readout；与旧
NL1 excess 或 outside-reference patch recovery 数值不能直接作强弱比较。

Frozen-message replay 每个 baseline 重建 native TGAT，保留原 top attention/normalization/
merger/decoder，只在 masks 下冻结 lower representations/root states。不是训练的一层模型、
自然历史干预或单独架构因果效应。标量幅度近似匹配不固定 message direction；frozen 对照
也可产生 organization response。只有在明确 gate 下才能称 full 比 frozen 放大。

两组 organization-strength 与 amplification gates 均失败。Full−frozen 的幅度差虽较小，
但其事件级 interaction residual 仍超过时间 controls；这表明该对照下的路径调制，不等于
自然机制唯一性、全 TGAT 普遍规律或新的 temporal-specific 定律。见
`TGAT_ORGANIZATION_MATCH_REPORT.md`。所有排除、失败初次运行和不同读数均独立保留。

## 2026-10-14: signed path-direction follow-up

两组各100个全新 query contexts/targets 与旧 selection 无交集；各20个旧 contexts 为描述性
development，无拟合/方向/阈值调优。仍为原 checkpoint 和 test 时间段，允许共享历史事件
或端点，不是新 checkpoint/未来时段/全 TGNN 泛化。所有新 features、permutation、focal B
先于完整 deletion outcomes 锁定，smoke cases 保留在完整100中。

Targeted panel 是 crossing 两侧保留的 root events 与 A/X lower-history 祖先的并集，排除
A/X，并纳入 shared/deep ancestors。它不是第21轮完整感受野或上轮 safe root 面板；范围
Wiki9–37、Reddit15–37 events/case。Retained B 删除采用 no-backfill，四条件等幅 controls。

主目标 R 是完整 signed deletion crossing change C 减去 top-only frozen-history C；另报
完整 C 与 |d_inside|−|d_outside|，不把有符号变化当成绝对重要性变化。梯度×局部状态差
预测需 outside/inside baseline、top-only masks 与 lower one-layer counterfactuals，明确
比 outside-only contrast 使用更多模型计算。Exact recomposition为outcome后identity，
不是forecast。Root梯度含Q/residual/merger；Key、Value leaf分别记录并经有限差分验证。

Value-only恢复旧profile与当前删除保留B的方向预测回答不同问题。单路径forecast不代表
自然因果贡献占比。Frozen-only对照沿用trained top aggregation/normalization/decoder，
不是重新训练的浅层网络。Path-count/attention-exposure仅作原方向的简单未拟合参考，不能
把它们的不同单位MAE、计算预算或低准确率当成公平学习模型比较或时间特有新颖性。

定向干预按输入+锁定预测选择最强反转，无反转则最大shift；≤2% norm calipers 在两个
inside条件native重验。它不是随机重排 prevalence。Deletion时按event ID固定幸存内容与
lag配对；joint-null重排幸存pairs，不因祖先B删除而重新分配其他事件时间。激活级干预
可能off-manifold，norm匹配不固定方向/attention。预测反转43/42，实际成功10/10；覆盖
足够但成功率低，两组定向gate失败。自然R方向gate两组通过，不能替代定向gate。

Accuracy只报实际幅度≥.01事件的方向，同时保留覆盖量、all-event MAE、三分类、中性及
失败。按query-cluster bootstrap，不将readout events当独立contexts。报告的time-control
median汇总和flip失败分类在label后增加，仅属描述性分析，未改任何预定主gate。全部
sources、raw outcomes、预测锁与内部独立审计保存；未声称外部复现或已知新颖性边界完整。

## 2026-10-15: forced admission×clock and outcome-informed reversal oracle

Stage A/B使用上一轮100+100已观察contexts。新off-diagonal counterfactuals在冻结方案后
计算，但不是新query holdout。所有case保留，Stage C依事先强度gate失败而跳过，不进行
新的条件预测或holdout rescue。固定结构fanout条件不替换、不调方向。

同一对A/X，root sample membership强制为outside/inside名单，在四个等幅time条件交叉。
强制逻辑作用于相同query (node,cutoff) 的每个depth，包括lower root state；其余lower
查询native recent-K。只允许strict-before-cutoff可见事件；deletion在固定K后mask并pad，
不backfill。这个对照包含人为强制gate，不必自然可达；只代表同事件对fixed-clock
admission，不代表一切generic neighbor replacement或所有GNN架构。

主面板为自然保留root与A/X祖先并集再取全部8格field交集，排除A/X，Wiki9–37、
Reddit15–37 events/case。相比上一轮2332/2189读数，本轮2331/2189；不是full-stream
或旧safe panel。相同固定B面板用于8格、full/frozen与time controls，避免支持集变化。

指标为signed deletion vector上的factorial分解：自然C=固定clock admission G+closed-gate
clock T+gate×clock I。Recursive vector=full−frozen，先做vector差再取mean-abs norm，
不是两个norm之差。主excess再减较大等幅time-control interaction norm，单位raw logit/
readout；不是NL1 behavior excess、organization×crossing effect或patch recovery。
Cosine、NL1和norm ratio仅作描述性接近度，不是归因百分比。Full/frozen使用同trained
upper attention/merger/decoder；frozen在每个baseline删除时冻结lower states，而非跨
conditions固定所有表示，也不是另训浅层模型。

两组强度gate失败，control-adjusted median区间均跨零。保留13/2个>.01 cases与小非零
effects，不把gate失败升级成等价检验、所有时间机制不存在或否认历史路径参与。当前
same-pair fixed-clock替换与自然crossing接近，削弱强temporal-specific机制主张。

Oracle与Stage A使用不同的原path-direction panel（2332/2189），不混同分母。候选池
事先固定为原最多64个permutations，保留原input screen、两inside时点<=2%norm calipers
及原crossing_inside向量变化/moved slots约束。所有合格候选/所有原panel事件都做exact
outcome计算；这不是prediction-only计算。旧最多8候选与完整池分开，保持原B或重选B
分开，原预测反转子集43/42与全部100分开，反转R、完整signed C和绝对重要性分开。

有限池oracle证明机会存在于这个activation-rebinding集合，不能当预测成功率、自然历史
prevalence、全干预空间上界或为何一阶近似失败的充分证明。原counterfactual/time-control
语义、event-ID-coherent assignment、joint-null和数值bounds不放宽。每例oracle选择及
旧锁定选择经native full query重验，选择本身明确outcome-informed。资料、归档、原始
vectors、8个smoke重复、58个检查和独立算术审计均保留，无外部复现或新颖性保证。

## 2026-10-15: exact physical-history route cancellation

本轮是经研究者新授权的一个候选，不将gate-clock失败重新解释为时间特有机制。旧100+100
为examined development；两个全新100-context集是同checkpoint/test frame下的prospective
replication，排除所有旧context/target。可以共享历史事件/其他端点，不代表新模型或未来
时间泛化。No-eligible queries1/4保留于100，不靠配额换样或按结果扩容。

只用两个fixed-clock contexts（旧/forced新root名单），不是再次比较不同timestamp。
稳定B面板沿用跨原8格保留、排除A/X的targeted定义；旧2331/2189、新2247/2249个
event–query readouts。不是所有stream events、旧full receptive field或safe-root面板。
Qualified event比例按query内eligible readout平均，再跨eligible queries平均；query
至少1个qualified的比例另列，不把重复event IDs当独立cases。

保持每context的unmasked computation固定，只让B删除诱发的lower-state差异通过R、K、V
的某些路线传递。直接top B mask在所有comparisons中不变；R含Q/residual/merger。
K/V两个投影不能算独立physical histories。Physical test一次改变整个一层packet：
neighbor的K/V一起变，root的完整root route一起变。p来自稳定packets的最大local-change
norm，事前无top masked logit/梯度/route outcomes；新context按相同event-ID semantic
packet对齐，不看结果换p。其补集可含多packets，不将两group当独立同分布自然处理。

主效应是对照d0后两physical route groups的signed indirect effects异号、各≥.01，以及
阻断一路能使recursive和完整deletion-effect的绝对值都增加≥.01。它不等于投影权重比例、
单个gradient项相消、删除前后预测跳变或crossing residual反转。|J|<=25% tag仅为描述性
approx-additivity；不强行additive attribution，不将physical-single-use的结构性零发生率
当reuse唯一机制证据。首次positive例为结果后说明，native复核不是新预测成功。

干预使用native factual/masked local states形成hybrid，所以是一种条件计算路径的因果
操作，未证明同一counterfactual可通过自然图修改实现。它测得特定模型的路径竞争，不
排除普通aggregation、normalization或已有神经网络interference原理，不保证literature
novelty。No TGAT training/vendor changes；两个logistic诊断拟合明确披露。

预定唯一When score是p与其他B-containing packets周围event IDs的mean Jaccard，去掉B。
它虽为结构度量，p的选择仍用局部一层删除计算，不是整套过程纯raw-history-only。四个
control features为路径数、过去pair frequency、p/补集的归一化local-change budgets；
classifier case weights和标准化只用旧development，参数固定不调。两数据集新features/
predictions与旧阈值先于新labels全局锁定；不使用新集median分组。继承的nested helper
键`overlap_development_median`只是该set描述，实际prediction threshold另有冻结字段。

新causal existence/prevalence与context modulation gates通过；正向overlap condition gate
失败。Coefficient−.1292在新labels前已知，仍依原计划独立复现causal效应；新AUC低于
预定.65，加overlap的Brier改善区间跨零，不把反方向或仅有causal存在换称可靠发生条件。
所有source/asset/archive hashes、native endpoints/clamps、64/67 tests、8 smoke及两种
独立算术audit保存，明确内部复核而非外部重复。强temporal-specific claim仍保持失败。


## 2026-10-15: channel intervention follow-up

本轮所有结果都是冻结原TGAT内activation干预。W只控制顶层attention分布，V只控制
neighbor Value内容，R控制root residual+merger；root Query变化属于W。底层attention
正常重算，不能将fixed-W结果概括成“所有Softmax均无关”。以top direct-only mask参考
冻结权重，保证各cell直接删除与支持集相同；未把含B的权重复制到已删除支持上。

Development是上一轮新query集合的再分析，只有本轮另选100+100能算该实验的新query
复核。选样排除全部旧context/target及继承排除，保持旧同checkpoint/test frame/目标事件
类型，允许共享其他历史和端点。Targeted retained panel、局部norm固定p、no-backfill及
>=.01的完整/间接gain标准不变。未以arm-specific面板替代共同eligible分母。

Rate先每query计算eligible事件合格比例，再跨queries平均；retention先每query计算
原full positives在某arm仍合格比例，再跨有full positives的queries平均。两者分母不同，
都不是模型解释贡献份额。保留qualified标签不自动说明路径符号/量值保持一致。所有CI
按query重采样；fixed-W与W-only对比使用paired差值，未凭重叠CI下结论。

保存all8cells，区分W-only、V-only、R-only以及V+R、W+V、W+R和三者；两个singleton
不合格而组合合格可能来自相反线性效应，并非自动证明非线性交互。Exact factorial项和
physical J只作为条件有限差分，不作唯一additive causal attribution。内部hybrid可不对应
自然可达历史；未证明top routing不重要、跨架构普遍性或novelty，原When失败保持。

全部新source/assets/协议和两sets先于任何channel outcomes全局锁定；71项tests、native
endpoint/逐cell hooks、smoke repeat和独立raw/selection/bootstrap/provenance audit PASS。
无main-model训练、classifier fitting、vendor修改或新增TGN结果。


## 2026-10-15: nonlinear-operation clamp interpretation boundaries

本轮使用第26节相同400 queries，development/replication是既有cohort名称，不声称新选样
或全新独立泛化。正常/固定顶层attention交叉L/M/D全部8子集；L固定mean+variance，
M/D分别固定top root-merger和affinity ReLU开关，不固定其输出，不改learned参数。

以direct-only删除为anchor、factual logit保持native，各cell共同d0。固定LN采用native
anchor输出加固定scale乘delta，避免reference浮点偏移；ReLU=anchor gate×当前input。
该模型依赖B/anchor且只作用于删除条件，是activation hybrid，不是自然可达历史、一整个
全局线性模型、原网络的唯一causal attribution或所有lower softmax均被关闭。

Fixed attention+全部下游clamps才有从physical packet delta到score的精确仿射关系，
normal attention+LMD仅在post-attention boundary之后仿射，上游可以仍交互。解析系数
不是原动态LayerNorm的local Jacobian；投影吻合是解释surrogate代数，而非预测新labels。

Oriented retention相对同attention模式native-downstream positives，要求同B/p的资格和
效应符号都保留。对原full positives保留率、label-only保留、created positives与all-eligible
率另列。失去某些抵消只说明对clamp有条件依赖，不证明层首次创造对立或唯一必要性。
所有阈值/门槛预设，query作为bootstrap单位；不把比例当贡献份额或生成新的When成功。
75tests、全部原native identities、first3全16cells hook验证、raw审计及独立native捕获
矩阵连乘affine audit通过；旧报告/源资产显式hash未变。

本轮报告另澄清：沿用的间接与完整blocking gains各自取max，两个argmax不必是同一阻断组。
未把原指标升级为“同一次阻断同时提高两者”，不更改任何旧label、source或门槛。


## 2026-10-15: common-hidden direction interventions

在原一层shared TGAT encoder的共同feature坐标中分解e_j=a_j·delta_j，固定top attention、
top LN statistics及两种ReLU masks。不是在不等宽的root/pre-LN拼接坐标中统一方向，
也不是完整nonlinear模型的新global decoder。lower计算仍native，anchor依赖B/direct mask。
保持每个a/delta欧氏norm和主p效应，primary donor是既有norm-selected p；备用方向来自
事前最大old-norm且跨context稳定的nonfocal。无undefined替换、无新增cohort，旧400cases
完整保留。备用分母与positive损失逐组披露，不救援primary失败门槛。

Effective-readout统一以原delta作数学因子，native验证使用等价Householder activation
旋转；不声称全局tied参数编辑或自然可达历史。共同正交坐标变化下结果不变，但未声明
在任意改变norm metric的可逆重参数化下不变。两方向统一后的零对抗是代数预期。

Retention相对实际affine positives，要求资格和原p/c符号；同样报告不带.01阈值的异号、
C变化及投影预算。固定向量norm不保证scalar magnitude不变，资格丢失不自动等于方向
对抗消失。比例不为原完整模型的解释份额；两个blocking gains取独立max，不加强为
同一组阻断同时最优。paired比较以query为bootstrap单位，不以readout独立计算。

Readout差异单独支持更多抵消，不等于每个自然模型例子的唯一/主导原因。方向来源改变
比例，尤其备用某些历史统一均值<50%；保留来源敏感性，不升级为普遍多数定律。
81tests、全向量/来源/统计/provenance audit、native实现和独立hidden-gradient核对通过。
原source/assets/旧报告显式hash不变。审计索引遍历与NPZ缓存工程修正保留旧helper；
科学计算与阈值未动。旧When和temporal-specificity失败仍保持，无training/novelty结论。

## 2026-10-15: endpoint-balanced reuse, prospective condition

Original checkpoints, positive query frame, K10, targeted retained-event panel,
no-backfill, stable focal and .01 nonlinear exact qualification retained. This
changes one positive historical-property hypothesis, not the mechanism or labels.
Two frozen small logistic diagnostics fit on original exact100+100 development;
new100+100 contexts/targets exclude every prior query-bearing dataset artifact.
Node/history overlap can remain; no future-time/new-model/general-TGNN claim.
Raw balance uses sampled memberships; full eligibility and controls remain
model-assisted. AUC pools eligible events with query-cluster uncertainty; Brier
and group rates are query-weighted. Source-locked actual working-tree bytes
archive the dirty anchor. No new SOTA/causal-condition/novelty claim. See
[report](TGAT_CANCELLATION_BALANCE_REPORT.md).

## 2026-10-15: feasibility-gated endpoint-balance intervention

Existing balance100+100 cohorts/checkpoints, not new query validation. Top root
memberships are forced among real visible past events; recursive lower states
recomputed natively. Same total physical count and focal B/p; first32 T/C per B,
next20 outside events/endpoint, fixed2% five-descriptor calipers, coverage>=30 EACH.
No effect outcomes if either coverage gate fails. Covariate matching cannot
establish isolation of message directions/content/lag even when it succeeds.
No raw-history natural-occurrence, generic TGNN, training-origin or novelty claim.
Preserve earlier predictive signal and its failed complete gate. See
[report](TGAT_BALANCE_INTERVENTION_REPORT.md).

## 2026-10-15: matched-support recruitment

Original TGAT assets, labels, panels and strict intervention rules unchanged.
The new estimand is explicitly the manipulable subpopulation of unused contexts,
not the previous unconditional100-query cohort. Two real-event sampler overrides
match five magnitudes, not full directions/content; no unique natural-history
causal law follows. Exact nonlinear primary FAIL and conditional affine secondary
PASS are distinct. Common donor is fixed from the OLD focal readout, same across
contexts, with per-packet coefficient norms preserved. No training/novelty claim.

## 2026-10-15: history-response coherence and conditional rotations

Original assets, exact nonlinear qualified label and targeted panel retained.
Score requires local one-layer B deletions but no full masked-query result/readout;
baseline includes both four old controls AND old count balance. Test population
is the first100 eligible unmatched cases in fixed support-screening ledgers,
outcome-unseen yet previously input-screened, disjoint from development and
sampler-effect cohort. Intervention inference is further restricted to67/34
cases with two nonzero endpoint sums, with one fixed pre-label B/query. A common
orthogonal transform changes cross-endpoint orientation while preserving each
packet norm and within-endpoint geometry. These deletion-conditional activation
hybrids need not be reachable histories. Prediction FAIL and rotation PASS stay
separate; neither repairs old failed gates. Shared histories and sequential
candidate exploration limit confidence; no architecture-general/temporal-specific/
novelty/training-origin claim. Audit replay batch correction is engineering-only,
post-outcome, disclosed; all original locks/outcomes and tolerances preserved.

## 2026-10-15: controlled early retraining, original trajectory unavailable

Original assets/vendor shared; all new weights isolated. Upstream learn_edge.py
omits the requested neighbor-count constructor argument, giving default20;
released weights' exact execution metadata is unavailable. Current explicitK10,
bs512,Adam1e-4,dropout.1 and1024 updates are a separate fixed mechanism experiment.
Sorted deterministic10% held-out nodes and correct partial batches differ from
upstream's unspecified set iteration/skipped-row code. No exact reproduction or
convergence claim. Performance uses pooled fixed512-positive/negative AUC per
split, not upstream batch-macro metrics. Strict prior graph visibility applies.

Real versus batch-balanced random supervision shares full initialization/input/
negative/dropout schedules within each seed pair. GPU MIG size differs between
some seed pairs due disclosed pre-mechanism scheduling; each pair shares hardware
and checkpoint RNGs are audited. Three seeds are replication units,32 conditional
old-development cases are diagnostic probes. Initial opposition, cosine/norm
controls, scale-sensitive qualification and activation-only rotations are reported
separately. This intervention isolates an objective change in this budget, not
specific link semantics, parameter mediation, full convergence or a universal
training origin. Prior prospective When failures are unchanged.
# 2026-10-15: controlled saved-state factors and nonlinear interface hybrids

No model retraining or original-asset changes. Frozen origin32-probe cohort,
three paired seeds/dataset, I/N/S states. Current follow-up was designed after
seeing endpoint cosine/norm summaries; only its new interventions were locked
before execution. No fresh population, confirmatory independence or general
TGNN claim. Previous training frequency and When failures stay unchanged.

Conditional8-cell u/n/d Shapley factors use shared within-seed coordinates,
fixed-attention/LN/ReLU effective coefficients and a focal/complement normalized
metric. They do not equal the earlier cross-endpoint same-role cosine statistic.
Auxiliary strong-recursive labels omit direct B effects, unlike the original
exact nonlinear qualified label. Magnitude attribution combines global scale
and relative path norms. Common matrix normalization leaves C unchanged.

Full nonlinear3x3 interface/top hybrids retain original qualified definition,
recompute attention/nonlinearities, and independently replay all logits natively.
The donor interface includes hidden histories AND top time/edge features, not
only the deletion changes used in the conditional factor. The upper receiver
contains attention, LN, merger, decoder, not only an angular readout parameter.
Off-diagonal distribution shift and unknown hybrid task performance limit
functional interpretation. Interface and conditional-factor contributions are
different estimands and cannot be added as unique training mediation shares.
All-order attribution avoids chosen-order rescue, but is coordinate-, reference-
and factorization-dependent. Only3 training replications, no pooled significance.
Raw fixed-.01 threshold growth and positive-scale-invariant C_native are both
reported; they need not move together. See [report](TGAT_TRAINING_FACTORS_REPORT.md).
# 2026-10-17: bounded signed pair explainer comparison

The user changed scope from passive mechanism discovery to candidate explainer
development. Old evidence and released TGAT weights/data remain frozen. New
targets come from QIEA-TGX's public TGAT factual-existing test tables, but a
hash-fixed40-target subset and deterministic six-event one-hop pool are used.
All competing local methods share those targets, candidates, original TGAT
inference, fixed recent-K no-backfill masking, one baseline and six native
single-event calls. The candidate adds a one-layer cached response and top
surrogate interaction. It is compared to additive single-event evidence,
recency and an offline all15-pair oracle; no same-protocol implementation of
QIEA, TempME or T-GNNExplainer has been run. Published metrics are NOT directly
comparable due candidate scope and deletion/retention semantics.

Counterfactual signed-probability gain and all-pair logit MAE pass both
predeclared bootstrap gates; factual probability-error fails Wikipedia. Query
bootstrap treats target queries as units, but targets may share nodes/history,
and40-query/dataset exploratory results are not independent external proof.
Majority unchanged selections and one large Wikipedia contribution limit the
practical breadth of the counterfactual improvement. Runtime measurements are
descriptive and do not establish efficiency superiority over the additive
control, whose separate wall-clock was not measured. No TGN/general TGNN,
larger explanation-budget or global explainability claim. See [report](TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md).


# 2026-10-18: context diagnostic comparison boundaries

The prospective diagnostic compares fixed Ridge and ExtraTrees regressors with
simple controls, stronger path-magnitude controls, and cancellation augmentation.
It is not an external explainer or diagnostic SOTA comparison. Endpoint is mean
absolute change in native logit deletion influence after other-event masking;
no label-preservation, predictive-accuracy or robustness conclusion follows.

Recorded target/context exclusions required a structural, pre-outcome change to
endpoint selection order because the original representative pool was exhausted.
This changes the conditional sampling frame; it cannot establish population
prevalence or new-model generalization. One empty Reddit target remains recorded
without replacement. Histories/endpoints may overlap; inference uses query clusters.

All four paired MSE improvement intervals include zero, so incremental diagnostic
value over strength controls is not established. The slight positive Reddit ridge
mean and residual-direction statistic cannot substitute for the failed gate.
See [full evidence and limitations](context_diagnostic_v1/REPORT.md).

## 2026-10-16: why diagnostic comparability

复用 TGAT Wikipedia/Reddit 原 full-panel100 中前 20 例与相同 checkpoints。所有新路径
比较在相同完整 non-boundary event panel 和 mask-after-K/no-backfill 条件下进行。
不把较早 Top-20-panel 恢复数值与本轮完整 panel 当成同一口径。

主读数为 raw logit-effect profile L1 distance reduction，次读数为 NL1 reduction；
均是 crossing 的恢复量，不是含等幅 control 的 dependency excess。数据集之间 raw
logit 尺度不同，不合并两组恢复数值或据其中位数比值作机制贡献百分比。

离线 replay 逐 baseline/deletion 与完整模型保持自然 logit/local identity，query 与
packet+query 对照既有 full-forward patch；各路径包含 self-transplant null。完整 query
拆为 score routing、pre-LayerNorm residual、merger skip，改变测量精度，不改原模型。

Affine decoder 是以 outside unmasked embedding 为唯一 anchor 的替代读取函数；全部
history/deletion 共用该函数。它不是重新训练的模型、不是预测性能提升，也不是无参考
依赖的因果贡献分解。Hybrid patch 不保证自然可达；匹配 deletion donor 不等于全局
固定 mediator。既有案例上的新路径测试属于探索性定位，不是未见 target 的确认性验证。

`WHY_QUERY_PATHS_REPORT.md` 为本轮结论依据。尤其保留 Reddit paired route comparison
未过标准，不能根据 Wikipedia 单组结果宣布某一路径普遍主导。

后续 affine packet×query factorial 在第一轮结果后单独冻结；完全复用这 40 例与
5,075 masks。它是针对第一轮歧义的探索性 follow-up，不是 40 个新增确认样本。
自然/实际 hybrid effects 与第一轮逐项精确一致；统一 affine map 应用于全部 factorial
组合。新交互定位到被重算的顶层 root module，但不识别其中唯一非线性，也不证明
这种交互具有 temporal specificity 或影响真实预测质量。两个 setting 的 raw logit
尺度不同，不合并范数或据其比值作跨数据集因果比较。
