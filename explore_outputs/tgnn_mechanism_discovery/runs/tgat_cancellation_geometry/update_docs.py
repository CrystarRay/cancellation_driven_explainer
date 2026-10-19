from pathlib import Path
import json
import re

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
a=json.loads((BASE/'results/tgat_cancellation_geometry_analysis.json').read_text())
proof=json.loads((BASE/'results/tgat_cancellation_geometry_coefficient_audit.json').read_text())

def pct(r):
    lo,hi=r['bootstrap_95_interval']
    return f"{100*r['mean']:.1f}% [{100*lo:.1f},{100*hi:.1f}]"

brief='；'.join(f"{d}: 统一历史方向保留{pct(a['datasets'][d]['replication']['old']['focal']['arms']['same_history_direction']['oriented_retention'])}、统一读出方向保留{pct(a['datasets'][d]['replication']['old']['focal']['arms']['same_readout_direction']['oriented_retention'])}" for d in ('wikipedia','reddit'))
rows=[]
for d in ('wikipedia','reddit'):
    for donor in ('focal','alternate'):
        s=a['datasets'][d]['replication']['old'][donor]
        for arm in ('actual','same_history_direction','same_readout_direction','both_same'):
            r=s['arms'][arm]
            rows.append(f"| {d} | {donor} | {arm} | {r['qualified_events']}/{r['defined_eligible_events']} | {pct(r['oriented_retention'])} | {pct(r['sign_opposition_retention'])} |")
table='\n'.join(['| 既有replication集 | 公共方向来源 | Cell | Qualified/defined eligible | 原affine positives同方向资格保留 | 异号保留（无幅度阈值） |','|---|---|---|---:|---|---|',*rows])

p=ROOT/'README.md';s=p.read_text();assert '历史方向与读出方向报告' not in s
paragraph=f'''最新完成history-change direction × effective-readout direction的2×2norm-preserving
干预，仍是同400 queries的fixed-attention+LMD模型：{brief}。
主路径作用保持不变，幅度控制与无阈值异号指标都保存；备用方向排序一致但比例变化，
不称唯一/普遍必要机制。81项tests、全部53392对packet向量及独立1418个系数核对通过，
见[历史方向与读出方向报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_GEOMETRY_REPORT.md)。

'''
p.write_text(s.replace('## 已实现的最小 pipeline',paragraph+'## 已实现的最小 pipeline'))

p=ROOT/'RESEARCH_HANDOFF_ZH.md';s=p.read_text()
s=re.sub(r'^> 当前优先级：.*$', '> 当前优先级：TGAT Why。第28节在共同一层hidden空间拆分历史变化方向与effective readout方向：读出差异可在统一历史方向时保留不少对抗，历史方向差异也支持较小子集；结论限于既有400 queries的固定attention+LMD干预，非训练原因或新cohort复现。',s,flags=re.M)
s+='''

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

'''+table+'''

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
'''+ '\n'.join(f"- {key}: {value}" for key,value in a['replicated_primary_gates'].items())+f'''

因此支持的解释是：**不同路径的有效读出方向差异，可以让同方向的历史变化产生正负
相反作用；历史方向差异也能单独维持一部分。** 统一读出方向会使更多既有对抗消失，
但不能称其每例唯一必要原因或把保留率当贡献占比。训练为何学到这些方向、raw-history
何时触发、TGAT/temporal特有性均未建立，原overlap/强时间机制失败保持。

主来源old-context物理eligible读数无undefined。备用来源Wiki dev/rep缺99/198读数、
2/6个affine positives；Reddit缺170/101读数、8/10 positives。逐组分母披露，不换样。
所有向量保存压缩NPZ（全53392组a/delta），每条有explicit vector_index和SHA256。
81项回归检查、4组smoke2病例及向量前缀精确重复；全事件actual p/c/all/d0匹配第27节。
First3/readout/context、两方向来源、全部4cell、p/c/all经native hooks独立验证。
原模型shared-hidden输入的独立autograd核对{proof['readouts_checked']}读数、
{proof['packet_coefficients_checked']}路径，最大a误差{proof['maximum_coefficient_error']:.3g}，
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
'''
p.write_text(s)

p=BASE/'SCIENTIFIC_CHANGELOG.md'
p.write_text(p.read_text()+f'''

## 2026-10-15: shared-hidden history/readout direction factorial

- 用户批准后冻结四格方向统一、primary p与一个input-only备用方向；保持每条delta/a norm，
  主p作用不变。沿用全部400既有queries、B/p/no-backfill及fixed-clock两个contexts，
  作用域为固定top attention+LMD的affine surrogate，不称新cohort/原网络全局线性。
- {brief}。异号保留（无幅度阈值）为64.0%/63.3% vs32.6%/43.4%。
  两数据集/旧新sets和备用方向下paired ordering一致，比例随来源变化，主gate不靠备用救援。
- 存在性和强readout-only persistence gate通过；strong history-only persistence失败；
  focal干预下readout-direction dependence通过，history-direction dependence失败。
  两方向同时统一后的零抵消只是代数sanity，不作新机制/非线性交互证据。
- 保存全部53392对packet向量与explicit索引，独立audit重算112800个方向cell、norm/
  labels/retention/来源覆盖/bootstrap/gates/全部source/archive hashes。81tests通过；
  first3×两方向×4cells×p/c/all/context native验证，smoke2及向量prefix完全重复。
- 独立common-hidden autograd核对1418系数/386读数，最大误差{proof['maximum_coefficient_error']:.3g}、
  delta误差0。Householder等价activation实现与effective-readout干预的区别明确披露。
- 仅审计代码修正JSON字典顺序检查并缓存NPZ解压，原helper/修正记录保留；未修改科学
  source、数据、labels、门槛、选择或数值bounds。4个科学jobs26368–26371全部成功，
  单线程CPU2:34–2:35；未有模型训练、vendor变更或TGN实验。
- 结论限于不同路径读出差异可使同方向历史变化投到分数两侧，历史方向差异也支持子集。
  不解释训练原因、When预测、temporal特有机制或新颖性。报告TGAT_CANCELLATION_GEOMETRY_REPORT.md。
''')
p=BASE/'COMPARABILITY_REPORT.md'
p.write_text(p.read_text()+'''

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
''')
print('Updated README, handoff section28, changelog and comparability report.')
