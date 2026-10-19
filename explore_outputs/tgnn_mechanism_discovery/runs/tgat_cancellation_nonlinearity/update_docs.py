from pathlib import Path
import json
import re

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
a=json.loads((BASE/'results/tgat_cancellation_nonlinearity_analysis.json').read_text())
proof=json.loads((BASE/'results/tgat_cancellation_nonlinearity_affine_audit.json').read_text())

def pct(r):
    lo,hi=r['bootstrap_95_interval']
    return f"{100*r['mean']:.1f}% [{100*lo:.1f},{100*hi:.1f}]"

summary='；'.join(f"{d}在fixed-top-attention下再固定L/M/D，原fixed-attention抵消的同方向保留率{pct(a['datasets'][d]['replication']['old']['fixed_attention']['arms']['freeze_all']['oriented_retention'])}" for d in ('wikipedia','reddit'))
rows=[]
for d in ('wikipedia','reddit'):
    for mode in ('dynamic_attention','fixed_attention'):
        for arm in ('freeze_ln','freeze_merger_relu','freeze_decoder_relu','freeze_all'):
            r=a['datasets'][d]['replication']['old'][mode]['arms'][arm]
            rows.append(f"| {d} | {mode} | {arm} | {r['qualified_events']}/{r['eligible_events']} | {r['qualified_queries']} | {pct(r['oriented_retention'])} | {pct(r['original_full_oriented_retention_descriptive'])} |")
table='\n'.join(['| 既有replication集 | Attention | 固定操作 | 合格/eligible | 有抵消queries | 对该attention native-downstream的同方向保留率 | 对原完整TGAT的同方向保留率（描述性） |','|---|---|---|---:|---:|---|---|',*rows])
flags='；'.join(f"{m}: 全固定substantial gate={g['substantial_all_frozen_oriented_retention']}, 单独固定层的required gates={g['substantially_required']}" for m,g in a['replicated_gates'].items())

p=ROOT/'README.md';s=p.read_text()
assert '下游非线性拆分报告' not in s
paragraph=f'''再按用户授权运行全部LayerNorm/merger-ReLU/decoder-ReLU冻结组合，正常与固定顶层
attention均测，在既有400 queries上完成。{summary}。
同方向保留要求原qualified状态及p/c符号均保留，比例不是因果份额。这些是已有cohorts的
新干预结果，并非又一批新样本复现；75项检查、raw审计和native捕获后的独立解析系数
校验通过。见[下游非线性拆分报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_NONLINEARITY_REPORT.md)。

'''
p.write_text(s.replace('## 已实现的最小 pipeline',paragraph+'## 已实现的最小 pipeline'))

p=ROOT/'RESEARCH_HANDOFF_ZH.md';s=p.read_text()
s=re.sub(r'^> 当前优先级：.*$', '> 当前优先级：TGAT Why。第27节完成下游LayerNorm统计量、merger/decoder ReLU全部冻结组合及精确仿射核对，区分通道定位和对动态非线性的依赖。既有400 queries复用，不称新cohort复现；旧时间特有机制与正向overlap条件仍失败。',s,flags=re.M)
s+='''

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

'''+table+f'''

Oriented retention先在每query的该attention-mode native-downstream positives内计算，
再跨有positive的queries平均；要求qualified且p/c符号方向保留。Created positives、
仅标签保留、对原full-model positives保留率和all-eligible rate均单列，不混分母/因果份额。
预定gates跨两数据集/两sets：{flags}。
Single-clamp required gate只指该条件干预下retention<=50%且95%上界<70%，不能把某些
readouts消失推成该层在原自然计算中“首次创造了反向作用”。

全部固定后，系数g由仿射surrogate推导，ep=g·(x0-xp)、ec=g·(x0-xc)，x拼接两个
endpoint的pre-LN和root-merger输入。它不是原LayerNorm动态统计的自然Jacobian，
也不是之前局部预测成功率。固定attention后物理boundary delta可加，J应在浮点误差内为0。
全部raw readouts均校验此identity。独立脚本不调用新replay/gradient函数，使用native
捕获的masks、原权重矩阵逐层解析推导g，检验首2query/每set/dataset/两个context全部
B：{proof['readout_modes_checked']}个readout/mode，最大投影误差
{proof['maximum_projection_error']:.3g} logit。支持的是明确的条件计算解释，不证明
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
'''
p.write_text(s)

p=BASE/'SCIENTIFIC_CHANGELOG.md'
p.write_text(p.read_text()+f'''

## 2026-10-15: downstream statistics/gate clamps and exact affine survival

- 用户要求全部运行，事前冻结L/M/D全部8子集及正常/固定顶层attention2条件；相同400
  既有queries、B面板、p/补集、outside旧/forced新context、no-backfill不变。明确不是新增
  cohort；新干预结果出炉前锁定新源码/协议/模型assets和旧读数，未搜索新样本。
- {summary}。
- 跨全部两datasets/两cohorts预设gate：{flags}。未将失败或反向结果更名为成功。
- Oriented retention要求资格和p/c符号同向，不把新生成或反向抵消算保留。按query
  bootstrap10000次，记录每cell的label-only retention、created cases、raw signed effects、
  physical J、gate-flip/LN响应与freeze-factorial有限差分，不称因果贡献百分比。
- Fixed-attention+LMD必须精确仿射、physical boundary changes可加，逐事件投影/加法
  校验<=1e-5。额外native捕获解析矩阵连乘（不调用新replay/autograd）验证
  {proof['readout_modes_checked']}个readout/mode，误差{proof['maximum_projection_error']:.3g}。
-75项tests通过、4组smoke2完整重复、全事件旧baseline及nativefull重验、first3全16cells
  native hooks和独立raw/provenance/bootstrap/gate审计PASS。测试API typo在pre-lock修正，
  失败日志保留；无结果后科学源码或bound修改，无训练/vendor/TGN/classifier变更。
- Jobs26364–26367单线程CPU。报告TGAT_CANCELLATION_NONLINEARITY_REPORT.md及PNG/PDF。
  作用域是条件hybrid机制，未解释训练为何形成此方向，未建立When、新颖性或跨架构结论。
'''.replace('-75项','- 75项'))

p=BASE/'COMPARABILITY_REPORT.md'
p.write_text(p.read_text()+'''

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
''')
print('Updated README, handoff section27, changelog and comparison boundaries.')
