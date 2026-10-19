# TGNN Mechanism Discovery

Git 仓库保留代码、配置、报告、图表及较小的实验结果。其余研究文件通过
[补充文件下载（GitHub Release）](https://github.com/CrystarRay/cancellation_driven_explainer/releases/tag/artifacts-v1)
提供：共 5,100 个文件，原始大小约 7.38 GiB，六个独立压缩包合计约 2.37 GiB，包含数据集、模型权重、
大型原始结果、详细运行记录、第三方源码和论文。仓库目前为私有，下载需要相应访问权限。
[产物清单](LOCAL_ARTIFACTS.json)记录下载地址、每个文件与压缩包的 SHA-256，以及外部源码仓库版本。
Git 内部文件、虚拟环境、Python 缓存、本机设置和凭据不在补充包中；具体 Git 排除规则见 `.gitignore`。

在仓库根目录执行以下命令下载、校验并恢复原始相对路径（需已登录 GitHub CLI）：

```bash
artifact_dir=$(mktemp -d)
gh release download artifacts-v1 --repo CrystarRay/cancellation_driven_explainer \
  --dir "$artifact_dir" --pattern '*.tar.gz' --pattern SHA256SUMS --pattern LOCAL_ARTIFACTS.json
(cd "$artifact_dir" && sha256sum -c SHA256SUMS) &&
  for archive in "$artifact_dir"/*.tar.gz; do tar -xzf "$archive" -C . || break; done
```

**2026-10-18：研究去留评估完成，建议暂停抵消主线的新增实验投入。** 已有原生路径抵消、历史平衡预测信号和局部成对选择收益仍保留；
定向文献复核显示一般抵消/路径解释/黑箱TGNN不可识别性已有前作，目前尚未建立
独立的时序原理、训练成因或稳定应用收益。评估没有启动新实验，也不证明该现象无价值。
见[评估全文与重启条件](explore_outputs/tgnn_mechanism_discovery/research_viability_20261018/REPORT_ZH.md)。

**2026-10-18：抵消的上下文敏感性诊断验证未通过。** 冻结TGAT，每个数据集40旧目标开发、
60新目标留出；Wikipedia60、Reddit59个目标适用，共1383个事件–查询对。预测其他历史事件
被屏蔽后，原事件删除影响的变化。加入抵消特征后，相对包含路径幅度的对照，线性/树模型
的MSE降低率为Wiki −0.04%/−0.41%、Reddit +0.54%/−0.22%，四个配对95%区间均含0。
这未建立抵消的额外诊断价值，也不是错误率或fidelity检验。预测预先锁定，原生重放审计通过。
原抽样池耗尽后在任何新评分前调整端点选择顺序，保留目标/上下文排除，失败记录与调整均披露。
见[完整诊断报告](explore_outputs/tgnn_mechanism_discovery/context_diagnostic_v1/REPORT.md)。

**2026-10-18：跨数据集/模型验证未达到四组全胜。** 使用QIEA原生预训练权重，
已完成Wikipedia/Reddit × TGAT/TGN、每组开发10例与固定验证10例的deletion-only CF比较。
真实联合校正和按删除规模分配搜索预算两个候选均保留。最新固定版在验证集的fidelity(pp)
为22.57/74.10/36.36/45.18，对应原生QIEA30.87/72.85/42.50/69.62；只有Reddit–TGAT
均值超过四个现有对手。此前Wikipedia–TGAT的领先未在新10例复现，不能宣称稳定SOTA优势。
表中解释独立原生重放通过；两版共用验证集，不可按验证结果挑版本再称盲测。
见[跨模型完整表格与审计](explore_outputs/tgnn_sota_comparison/runs/qiea_cross_model_v2/REPORT.md)
及[第一轮与失败定位](explore_outputs/tgnn_sota_comparison/runs/qiea_cross_model_v1/REPORT.md)。

**2026-10-18：第一条机制引导组合搜索已完成。** 保持评分器和原生删除协议不变，
加入beam4、双事件扩展和替换。另一组固定10例上，新版35.20pp，旧版33.64pp，
同搜索的单事件相加对照27.80pp；原生QIEA33.79pp。机制相对相加对照的配对区间
为正，但搜索提升和相对QIEA的区间仍含0，不能宣称稳定beat SOTA。100个解释独立
重放通过。见[组合搜索报告](explore_outputs/tgnn_sota_comparison/runs/qiea_combination_v1/REPORT.md)。

**2026-10-18：按用户要求改用复制的QIEA-TGX native，只做deletion。**
已复用预训练权重完成Wikipedia/TGAT原生10目标先导，并独立重放5方法50个解释。
Ours fidelity为35.48pp，未超过原生QIEA39.14pp或GreeDy39.33pp；CoDy使用明确披露
的QIEA模型/删除预算适配，TGNNSHAP本宿主接口尚未完成。见
[原生10样本报告](explore_outputs/tgnn_sota_comparison/runs/qiea_native_deletion_pilot10_v2/REPORT.md)
和[独立框架入口](explore_outputs/tgnn_sota_comparison/qiea_native/README.md)。

新的应用方向：基于历史作用抵消机制，构建**有符号成对交互解释器**。
固定六事件/40目标查询的TGAT候选试验中，成对删除预测与反事实选对相对同预算
单事件相加对照在Wikipedia、Reddit均通过预定判据；事实选对仅Reddit通过。
这不是与QIEA/TempME同口径的大范围explainer性能主张。
见[候选解释器报告](explore_outputs/tgnn_mechanism_discovery/TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md)。

最新受控拆分：复用18个已有检查点，不新增训练。方向对归一化抵消的稳定贡献=FAIL；
读出幅度对条件强递归抵消率的贡献=PASS；历史表示接口对完整非线性强抵消率的贡献=PASS。
不能把训练后的功能增强主要归因于方向更相反；Wikipedia完整强抵消率增加时，平均归一化抵消反而下降。
见[训练因素验证报告](explore_outputs/tgnn_mechanism_discovery/TGAT_TRAINING_FACTORS_REPORT.md)。

最新Why实验：固定1024更新、两个数据集各3个种子，正常/打乱监督共享初始化、输入与dropout，
同32个query追踪读出、完整抵消及方向干预。反向读出比例稳定增加=FAIL；相对初始化R增加>=.20=FAIL；完整非线性强抵消增加=PASS；最终方向干预=PASS。
这是有界早期重训练，原权重训练日志不完整，不能称原训练轨迹复现。
见[训练来源报告](explore_outputs/tgnn_mechanism_discovery/TGAT_TRAINING_ORIGIN_REPORT.md)。

此前受控When步骤：两端各一次真实事件采样替换，在路径数固定、五项幅度<=2%匹配下，
Wiki/Reddit仅11/100、5/100 queries合格，未通过配对覆盖门槛，未运行效应检验。
这是可行性结果，见[干预可行性报告](explore_outputs/tgnn_mechanism_discovery/TGAT_BALANCE_INTERVENTION_REPORT.md)。

此前完成When候选的新100+100案例检验：跨预测端点的历史复用均衡度未通过两数据集预定条件门槛，
正向score AUROC=0.6701/0.6403。
原始抵消机制复现与发生条件预测分开报告，见
[跨端点复用条件报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_BALANCE_REPORT.md)。

通俗进度总结见[研究交接文档第 29 节：目前我们知道了什么](RESEARCH_HANDOFF_ZH.md)。
该节集中说明已验证的现象、抵消如何产生，以及 Why / When / 泛化尚未解决的部分。

这个仓库原先用于受控诊断 TGNN 如何使用历史信息；现在以这些机制证据探索新的 explainer 候选，不复用旧的
Operation-Aware 研究主张。2026-10-13 闭环确认了两个有明确适用范围的行为：冻结 TGAT 上的
**Sampling-Gated Historical Dependency Recomposition**，以及冻结 TGN replay 估计量上的
**Memory–Neighborhood Interference**。

2026-10-14 新增同口径 TGN 采样重组复现：相同 100 targets 和完整事件面板、等幅时间
controls、no-backfill、排除边界事件对。TGN excess 中位数 0.01234，区间
[0.00192, 0.04207]，72/100 为正；有信号，但**未通过 median ≥0.10 的完整复现门槛**。
严格保留事件中位数 0.00707，69/100 为正。当前证据为有限的跨模型支持，不能把 TGAT
上强而稳定的重组泛化成所有 TGNN 的规律。见
[TGN 采样重组报告](explore_outputs/tgnn_mechanism_discovery/TGN_BOUNDARY100_REPORT.md)。

2026-10-16 新增 [why 路径诊断](explore_outputs/tgnn_mechanism_discovery/WHY_QUERY_PATHS_REPORT.md)：
在 Wikipedia/Reddit 各 20 个既有冻结案例上，拆分 root-query 的 attention-score、
pre-LayerNorm residual、merger skip 三条路径。Merger skip 在两组均有正向恢复证据；
单一路径相对优胜尚未跨 setting 确认。固定 affine decoder 后仍有明显重组，同时
decoder residual 不小。所有数值 gates、算术复核及 39/39 回归检查通过；属于探索性机制
约束，不是唯一自然机制或独立 holdout 结论。

同日完成[后续 affine factorial](explore_outputs/tgnn_mechanism_discovery/WHY_AFFINE_FACTORIAL_REPORT.md)：
在相同 40 例中去除最终 decoder 非线性后，packet×query 的删除响应交互仍全部超过
预定数值 floor，支持部分交互在顶层 root module 内形成。最终 decoder 也会明显调制
交互；softmax/LayerNorm/merger 的相对作用与事前可预测条件仍待判别。

此前聚焦 TGAT 的 Why。新增 Wikipedia/Reddit 各 100-case 路径拆分：candidate Value-only
移植分别有 88/100、85/100 正向恢复，距离减少中位数 0.05048/0.03647；Key-only 与纯
projected-Query-only 的总体区间均跨零。旧 `root_query` 实际同时改动 Query、attention
residual 与 merger 输入，新实验将三者分开。归一化聚合本身可产生此类上下文依赖；目前
定位到充分计算路径，尚未建立唯一机制。见
[TGAT Why 报告](explore_outputs/tgnn_mechanism_discovery/TGAT_WHY_PATHS_REPORT.md)。

新增 TGAT 事前强弱预测：在两个数据集各 100 个全新 context 上，跨界前测得的 historical
message contrast 与重组强度相关，Spearman rho=0.5206/0.4160，均通过预定预测门槛。
但完整 token contrast 同样能预测，加入 history 的回归误差改善区间均跨零，尚不能支持历史
组织特有的解释。所有预测先于新 outcomes 锁定；41/41 检查及独立算术审计通过。见
[历史属性预测报告](explore_outputs/tgnn_mechanism_discovery/TGAT_HISTORY_PREDICTION_REPORT.md)。

进一步完成历史组织干预：70/100 Wiki、81/100 Reddit cases 在 Value/Key replacement gap
幅度误差≤2% 下，改变 lower-history 的 event–lag 配对。Full TGAT 的 raw interaction
中位数为 0.00710/0.00583 logit/readout，低于本轮预设 0.01 强度门槛；相对 frozen-message
comparator 的幅度增量为 0.00075/0.00096，未通过 amplification gate。事件级 interaction
向量仍有 control-adjusted 差异，不能将幅度相近解释为历史路径无关。45/45 检查和算术审计
通过，见 [组织干预报告](explore_outputs/tgnn_mechanism_discovery/TGAT_ORGANIZATION_MATCH_REPORT.md)。

此前完成 TGAT 带符号历史路径预测：Wikipedia/Reddit 各 100 个全新 contexts，先锁定
局部 Jacobian 预测与干预对象，再测完整 deletion outcomes。历史路径 residual R 的方向
准确率为 88.9%/89.8%，完整 signed crossing change 为 91.2%/93.6%；单用 Value 预测 R
仅 65.1%/35.3%。自然方向 gate 两边通过，但预选反转干预仅成功 10/43、10/42，定向
干预 gate 两边失败。该预测使用 outside/inside baseline 和局部历史删除计算，**不是原始
历史上的简单发生条件，也不是 outside-only 预测**。51/51 检查、4 smoke 重复和独立
算术审计通过，见 [路径方向报告](explore_outputs/tgnn_mechanism_discovery/TGAT_PATH_DIRECTION_REPORT.md)。

2026-10-15 完成 aggressive 四格反证：在上述已有 100+100 contexts 上，拆开 root admission
与时间变化。固定时间换入同一事件，与自然 crossing 的完整作用变化向量 cosine 中位数
0.9911/0.9946；递归 gate×clock interaction 扣除等幅时间 controls 后，中位数
−0.000089/−0.000083，区间均跨零，两组强特有效应 gate 失败。按事先约定停止强化这一
主张，不启动新的 100+100 条件预测。另做有限 oracle，最多64个候选、norm calipers不放宽，
仅35/100、25/100案例存在可反转的某个 B；这是事后能力诊断，不是预测成功率。58/58检查、
8个smoke重复和独立审计通过，见 [四格对照与反转诊断报告](explore_outputs/tgnn_mechanism_discovery/TGAT_GATE_CLOCK_REPORT.md)。

随后按用户新授权检验“复用历史路径之间的抵消”，没有重启时间特有效应主张。Exact
physical-packet干预在200个旧contexts及200个新contexts上完成；新Wiki/Reddit分别有
95/100、76/100 queries出现合格抵消，eligible event–query读数的query-weighted比例为
26.6%/24.0%。删除B时阻断一个路径组，能使其完整删除效应幅度增加≥.01 logit，同时
两组间接效应符号相反；67项检查和独立审计通过。保持时间不变的换邻居，在70/57个新
queries改变抵消状态。不过预定“周围历史overlap越大越易抵消”条件失败，AUC=.438/.466，
控制频率/路径数/变化幅度后的Brier增益区间均跨零。当前支持明确的条件计算行为，尚无
可靠简洁When或跨架构新颖性结论。见[精确抵消与新案例报告](explore_outputs/tgnn_mechanism_discovery/TGAT_EXACT_CANCELLATION_REPORT.md)。

随后按用户授权完成顶层attention/content/root-bypass拆分：复用上一轮新100+100作为
本轮development，另选100+100未用context/target复核。三通道W/V/R全部8格、同p/补集/
全部physical packets、同fixed-clock旧/新context；wikipedia: fixed-attention保留68.2% [61.8,74.2]、attention-only保留23.0% [17.5,28.7]；reddit: fixed-attention保留62.3% [53.8,70.9]、attention-only保留15.4% [9.8,21.5]。
三通道分别指顶层attention分布、neighbor Value内容、root residual+merger，根节点进入
Query的变化归W。只冻结顶层权重，底层attention仍正常重算；不把retention当因果份额。
71项检查与独立审计通过，见[顶层通道拆分报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_CHANNELS_REPORT.md)。

再按用户授权运行全部LayerNorm/merger-ReLU/decoder-ReLU冻结组合，正常与固定顶层
attention均测，在既有400 queries上完成。wikipedia在fixed-top-attention下再固定L/M/D，原fixed-attention抵消的同方向保留率85.6% [80.9,89.9]；reddit在fixed-top-attention下再固定L/M/D，原fixed-attention抵消的同方向保留率85.5% [79.4,91.0]。
同方向保留要求原qualified状态及p/c符号均保留，比例不是因果份额。这些是已有cohorts的
新干预结果，并非又一批新样本复现；75项检查、raw审计和native捕获后的独立解析系数
校验通过。见[下游非线性拆分报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_NONLINEARITY_REPORT.md)。

最新完成history-change direction × effective-readout direction的2×2norm-preserving
干预，仍是同400 queries的fixed-attention+LMD模型：wikipedia: 统一历史方向保留58.9% [51.9,65.9]、统一读出方向保留28.5% [22.3,35.2]；reddit: 统一历史方向保留58.5% [49.2,67.8]、统一读出方向保留36.3% [27.0,46.1]。
主路径作用保持不变，幅度控制与无阈值异号指标都保存；备用方向排序一致但比例变化，
不称唯一/普遍必要机制。81项tests、全部53392对packet向量及独立1418个系数核对通过，
见[历史方向与读出方向报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_GEOMETRY_REPORT.md)。

## 已实现的最小 pipeline

1. 严格加载 Wikipedia、TGAT checkpoint 和 QIEA recent-K sampler；
2. 对同一个真实历史事件只改变 timestamp，使它从 rank K+1 跨入 rank K；
3. 同时运行两个等幅、但不跨边界的时间移动 control；
4. 记录 logit、两跳 sampled occurrence/path 和 unique event set；
5. 对 smoke cases 计算 causal single-event deletion profile。删除发生在 Top-k 截断前，
   因此会从真实历史中 backfill，而不是留下 padding。

干预层的固定语义是：稳定重排 `(timestamp, event_id)` → 严格 `timestamp < cutoff` → 删除
事件 → recent `[-K:]` → 左对齐 padding。这与冻结 checkpoint 使用的 QIEA TGAT 一致。

## 运行

当前机器上经过验证的环境是 `TemGX`（CPU）：

```bash
PYTHONPATH=src /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.cli --config configs/wikipedia.yaml
```

不依赖 pytest 的结构回归测试：

```bash
/home/chenruizhang/.conda/envs/TemGX/bin/python tests/run_tests.py
```

默认结果写入：

`explore_outputs/tgnn_mechanism_discovery/results/sampling_cliff_smoke.json`

## 当前证据等级

- TGAT behavior：在 Wikipedia 与 Reddit 两个冻结 dataset/checkpoint setting 中确认；完整感受野、
  no-backfill、non-boundary 和 matched-K 检查均完成。
- TGAT mechanism：lower historical packet、content–lag binding 与 root historical query 得到
  activation-level 定位和路径充分性支持；不声称唯一自然因果机制。
- Equifinality：原预注册的 RBO prevalent-decoupling 假设未成立；NL1 版本只是定义敏感的少数表型。
- TGN：prospective 80-case holdout 通过两个预注册门槛，支持 Memory–Neighborhood Interference，
  尚未做跨数据集复现。
- TGN 采样重组：新增 100-case 匹配复现有较弱信号，原定强度门槛未通过；与上面的
  memory-interference endpoint 分开报告。运行入口为 `sampling_cliff.tgn_boundary`，配置为
  `configs/tgn_wikipedia_boundary100.yaml`，35/35 回归检查通过。
- TGAT Why：两个数据集各 100-case 探索性路径拆分完成；当前 38/38 回归检查通过。
  机制读数沿用旧 joint-path 的 18-event non-boundary panel，未与 full-panel 行为读数混用。
- TGAT prediction：新增 200 个全新 context 的 prospective test，完整 non-boundary/no-backfill
  面板、原时间 controls；历史 message contrast 有预测性，额外解释价值未建立。当前检查 41/41。
- TGAT organization：151 个 matched cases 的安全保留 root-event 面板，history rebinding 有
  可测响应，但强度/放大 gates 均未通过；区分幅度增量与事件级向量调制。当前检查 45/45。
- TGAT direction：200 个新 contexts，root + Key + Value 的局部计算近似可预测历史路径
  residual 及完整变化方向；预选反转成功率约 24%，不能声称可靠控制。当前检查 51/51。
- TGAT specificity：新增 gate×clock 对照在原200例上未支持强时间×递归历史特有效应；
  同事件对固定时间替换已重现主要模式。强机制路线停止，保留普通替换下的多路径作用。
  Oracle有限池能力与预测成功分开；当前检查58/58。
- TGAT exact cancellation：独立的新200 queries复现物理历史packet间抵消与context调制，
  unmasked baseline固定，native干预重验。预定overlap发生条件失败，不反转方向救援；
  保留activation-hybrid、targeted panel与原checkpoint范围。当前检查67/67。
- TGAT signed-pair explainer：冻结六事件成对删除候选在Wikipedia/Reddit各40个先导目标后，
  于互斥剩余目标59/60、60/60条件验证：成对预测与反事实选对判据均通过；事实解释判据失败。
  原全60协议因Wiki一个目标历史不足六事件而失败，不能视作全覆盖或公开方法SOTA。
  见[先导报告](explore_outputs/tgnn_mechanism_discovery/TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md)
  与[留出验证报告](explore_outputs/tgnn_mechanism_discovery/TGAT_SIGNED_PAIR_VALIDATION_REPORT.md)。

原生解释器比较基础设施：以 TGNNSHAP 作者框架为主，保留 TemGX/CoDy/TempME
官方独立入口，见[运行说明](explore_outputs/tgnn_sota_comparison/native_framework/README.md)。
Ours 已在完整训练权重上完成10个真实时间测试目标的原生评测与独立重放。
**此前“beat 原版/SOTA”的结论已撤回。** 删除式与保留式fidelity被用于不成立的
胜出解读；按TGNNSHAP论文的保留式定义，TGNNSHAP在同一10目标上优于Ours。
三方法、两种扰动的3120点重新前向核查已完成；历史数值和文件均保留。
见[协议审计与撤回说明](explore_outputs/tgnn_sota_comparison/runs/native_pilot10_protocol_audit/REPORT.md)。

2026-10-13 历史闭环结论见
`explore_outputs/tgnn_mechanism_discovery/FINAL_CLOSURE_REPORT.md`，独立审计见
`explore_outputs/tgnn_mechanism_discovery/FINAL_EVIDENCE_AUDIT.md`。机器可读证据矩阵位于
`explore_outputs/tgnn_mechanism_discovery/results/closure_summary.json`。

- TGAT controlled balance support: prospective recruitment with unchanged strict
  matching yields31/46 matched queries. Exact nonlinear primary gate fails;
  separately frozen conditional affine readout-direction dependence passes both
  datasets. See [report](explore_outputs/tgnn_mechanism_discovery/TGAT_BALANCE_SUPPORT_REPORT.md).
- TGAT historical-response alignment: a frozen orthogonal activation test raises
  exact nonlinear strong-cancellation frequency by26.9/29.4 percentage points on
  67/34 defined Wikipedia/Reddit queries; the separate prospective prediction
  gate fails. Conditional model-assisted computation, not a natural-history law.
  See [report](explore_outputs/tgnn_mechanism_discovery/TGAT_HISTORY_COHERENCE_REPORT.md).
