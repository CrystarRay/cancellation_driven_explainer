from pathlib import Path
import json
import re

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
a=json.loads((BASE/'results/tgat_cancellation_channels_analysis.json').read_text())

def percent(r):
    lo,hi=r['bootstrap_95_interval']
    return f"{100*r['mean']:.1f}% [{100*lo:.1f},{100*hi:.1f}]"

rows=[]
for d in ('wikipedia','reddit'):
    arms=a['datasets'][d]['replication']['old']['arms']
    for arm in ('full','fixed_attention','attention_only','value_only','root_only'):
        s=arms[arm]
        rows.append(f"| {d} | {arm} | {s['qualified_events']}/{s['eligible_events']} | {s['qualified_queries']}/100 | {percent(s['rate'])} | {percent(s['retention'])} |")
table='\n'.join(['| 新100例 | 通道 | Qualified/eligible | 有抵消queries | Query-weighted rate [95% CI] | 原full positives的保留率 [95% CI] |',
                 '|---|---|---:|---:|---|---|',*rows])
gates=', '.join(f'{k}={v}' for k,v in a['replicated_existence_gates'].items())
summary='；'.join(f"{d}: fixed-attention保留{percent(a['datasets'][d]['replication']['old']['arms']['fixed_attention']['retention'])}、attention-only保留{percent(a['datasets'][d]['replication']['old']['arms']['attention_only']['retention'])}" for d in ('wikipedia','reddit'))

p=ROOT/'README.md'
s=p.read_text()
needle='## 已实现的最小 pipeline'
paragraph=f'''随后按用户授权完成顶层attention/content/root-bypass拆分：复用上一轮新100+100作为
本轮development，另选100+100未用context/target复核。三通道W/V/R全部8格、同p/补集/
全部physical packets、同fixed-clock旧/新context；{summary}。
三通道分别指顶层attention分布、neighbor Value内容、root residual+merger，根节点进入
Query的变化归W。只冻结顶层权重，底层attention仍正常重算；不把retention当因果份额。
71项检查与独立审计通过，见[顶层通道拆分报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_CHANNELS_REPORT.md)。

'''
assert '顶层通道拆分报告' not in s
p.write_text(s.replace(needle,paragraph+needle))

p=ROOT/'RESEARCH_HANDOFF_ZH.md'
s=p.read_text()
s=re.sub(r'^> 当前优先级：.*$', '> 当前优先级：TGAT Why。第26节完成顶层attention/Value/root-bypass通道拆分及新200-query复核。第24节时间特有机制与第25节正向overlap条件仍保持失败，不以通道结果救援。',s,flags=re.M)
s+='''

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

'''+table+f'''

保留率分母是每query原full-qualified读数，先query内平均再跨有positive的queries平均，
不是模型因果贡献比例；rate以每query eligible读数为分母。原full-positive某arm仍qualified
并不证明各路径数值或符号完全不变，更不证明某通道是唯一自然机制。
预设existence gates（每dataset/set>=10queries）：{gates}。
Substantial fixed-attention retention gate（>=30full-positive queries、mean>=50%、下界>30%）
跨两数据集/旧新两sets：{a['replicated_substantial_fixed_attention_retention']}。
固定attention保留率是否稳定高于attention-only（所有paired95%下界>0）：
{a['fixed_attention_retention_consistently_higher_than_attention_only']}。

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
'''
p.write_text(s)

p=BASE/'SCIENTIFIC_CHANGELOG.md'
p.write_text(p.read_text()+f'''

## 2026-10-15: top attention versus Value/root channels of exact cancellation

- 用户批准三组实验；因原TGAT包含root residual/merger，事前扩为可审计W/V/R全部8格，
  不遗漏root bypass或将Query与bypass混算。原模型与科学源文件不改，新模块独立。
- 复用上一轮新100+100为development，再选context/target排除的新100+100复核。
  全部两sets/数据集先全局lock，source/assets归档；同retained面板、固定p、同outside
  时间旧/新root名单、no-backfill。未按channel outcomes选样或换p。
- {summary}。
- 预定existence gates跨四组：{gates}；substantial fixed-attention retention=
  {a['replicated_substantial_fixed_attention_retention']}。未把失败gate改名救援。
- 同时保存single/pair/triple WVR交互与physical-path nonlinear J；分母为query-weighted
  eligible-readouts或原full positives，各自明确，未解释为因果贡献份额。
- 71项检查、四组smoke2完整重复；所有full readouts均对native masked model重验，
  旧set full physical records精确重现；first3/p/c/all8cells/context的native hooks独立验证。
  独立audit代数、source/archive/asset hashes、完整新选样与query-bootstrap/gates PASS。
- 两个preparation jobs26358/26359和四个outcome jobs26360–26363，单线程CPU；
  无训练、diagnostic fitting、vendor改动或TGN实验。范围只含顶层，底层attention仍变化。
- 报告TGAT_CANCELLATION_CHANNELS_REPORT.md及PNG/PDF，旧overlap条件与时间特有机制
  继续标记失败，When及novelty未建立。
''')
p=BASE/'COMPARABILITY_REPORT.md'
p.write_text(p.read_text()+'''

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
''')
print('Updated README, handoff section26, scientific changelog and comparability report.')
