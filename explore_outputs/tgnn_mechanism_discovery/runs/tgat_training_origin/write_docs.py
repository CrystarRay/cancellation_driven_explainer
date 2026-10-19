from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[4];BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
a=json.loads((BASE/'results/tgat_training_origin_analysis.json').read_text())
rows=[]
for ds,d in a['datasets'].items():
    for r in d['per_seed']:
        rows.append(f"| {ds.title()} | {r['seed']} | {r['initial_R']:.3f} | {r['normal_R']:.3f} | {r['shuffled_R']:.3f} | {r['normal_validation_auc']:.3f}/{r['shuffled_validation_auc']:.3f} | {r['normal_qualified_fraction']:.3f}/{r['shuffled_qualified_fraction']:.3f} | {r['normal_rotation_contrast']:+.3f} |")
verdict='；'.join(f"{name}={a[key+'_result']}" for key,name in [('amplification','反向读出比例稳定增加'),('created','相对初始化R增加>=.20'),('functional','完整非线性强抵消增加'),('when','最终方向干预')])
p=ROOT/'RESEARCH_HANDOFF_ZH.md';text=p.read_text();assert '## 34.' not in text
section=f'''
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

**预定两数据集完整门槛：{verdict}。** 所有门槛分别保留，不用其他正结果挽救失败项。
三seed为训练重复单位；query不是额外独立训练。保存连续cosine、读出范数、全部时间点和
same-endpoint controls，完整qualified率对logit量级敏感。

| 数据集 | Seed | 初始R | 正常最终R | 打乱最终R | 最终validation AUC正常/打乱 | 最终qualified正常/打乱 | 正常最终high-low |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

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
'''
text+=section
lines=text.splitlines();lines=[('> 当前优先级：Why。第34节完成固定预算配对重训练，训练来源与When边界分开判定；'+verdict+'。') if line.startswith('> 当前优先级：') else line for line in lines]
text='\n'.join(lines)+'\n';text=text.replace('> 通俗总结见第29节；2026-10-15最新条件检验与边界见第32–33节。','> 通俗总结见第29节；最新When条件见第32–33节，配对训练Why检验见第34节。')
text=text.replace('对训练好的模型，读出方向差异可以解释一部分；训练为什么学出这些方向尚未检验。','对训练好的模型，读出方向差异可以解释一部分；第34节配对早期重训练已检验任务监督作用，完整训练起源与适用范围依该节门槛判断。')
p.write_text(text)
p=ROOT/'README.md';text=p.read_text();head=f'''最新Why实验：固定1024更新、两个数据集各3个种子，正常/打乱监督共享初始化、输入与dropout，
同32个query追踪读出、完整抵消及方向干预。{verdict}。
这是有界早期重训练，原权重训练日志不完整，不能称原训练轨迹复现。
见[训练来源报告](explore_outputs/tgnn_mechanism_discovery/TGAT_TRAINING_ORIGIN_REPORT.md)。

'''
text=text.replace('# TGNN Mechanism Discovery\n\n','# TGNN Mechanism Discovery\n\n'+head,1).replace('最新受控When步骤：','此前受控When步骤：').replace('最新完成When候选的新100+100案例检验：','此前完成When候选的新100+100案例检验：');p.write_text(text)
p=BASE/'SCIENTIFIC_CHANGELOG.md';p.write_text(p.read_text()+f'''
## 2026-10-15: paired early-training origin and When boundaries

Six paired real/shuffled-supervision trajectories,3 seeds per dataset,1024 updates,
fixed0/1/8/64/256/1024 snapshots and32 membership-only selected cases/dataset.
Shared exact initial states, inputs/negatives and per-step dropout; frozen global
split/schedule/source/asset/probe lock before execution. Results: {verdict}.
No gate rescues another; all init/null/seed results retained.98 checks,72 checkpoint
and independent raw role/label/performance/native replay audit pass. This is a
bounded early-training objective intervention, not original-checkpoint provenance
recovery or convergence/unique-cause/novelty evidence. Pre-mechanism GPU scheduling
deviation uses smaller same-generation MIGs for unstarted pairs, documented with
cancelled pending accounting and matched within-pair hardware. Prior experiments
preserved. [Report](TGAT_TRAINING_ORIGIN_REPORT.md).
''')
p=BASE/'COMPARABILITY_REPORT.md';p.write_text(p.read_text()+'''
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
''')
print('Research handoff, README, scientific and comparability records updated')
