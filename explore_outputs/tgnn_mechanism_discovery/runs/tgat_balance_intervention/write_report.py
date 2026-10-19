from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_balance_intervention'
a=json.loads((RESULTS/'tgat_balance_intervention_analysis.json').read_text())
audit=json.loads((RESULTS/'tgat_balance_intervention_audit.json').read_text())
assert audit['status']=='PASS'
rows=[]
for dataset,s in a['datasets'].items():
    q=s['query_best_maximum_discrepancy_quantiles']
    median=f'{100*q[2]:.2f}%' if q else 'undefined'
    rows.append(f"| {dataset.title()} | {s['structurally_eligible_queries']}/100 | {s['matched_queries']}/100 | {median} | {'Pass' if s['feasibility_gate'] else 'Fail'} |")
go=a['proceed_to_outcomes']
verdict='通过配对覆盖门槛' if go else '未通过配对覆盖门槛，未运行效应检验'
lead=('Both datasets meet the prespecified matching coverage requirement; the locked effect results are reported below.'
      if go else 'The bounded real-event sampler-override design fails the prespecified matching coverage requirement. '
      'No new full-query deletion/path-effect outcome was computed on either dataset. This is a feasibility result, not evidence that balance has no causal effect.')
extra=''
if go:
    extra='\n## Conditional effect result\n\n'+a['primary_result']+'\n\n'
    for dataset,s in a['datasets'].items():
        extra+=f"{dataset}: oriented qualification contrast {s['primary']}; conditional affine endpoint-cancellation contrast {s['affine_endpoint_cancellation_change']}.\n\n"
text=f'''# Can endpoint balance be changed with matched real-event sampler overrides?

2026-10-15. **{verdict}。** Candidate-only, non-training, existing Wikipedia/Reddit100+100 queries.

{lead}

## Frozen feasibility result

| Dataset | Queries with structural treatment AND control | Queries matched on all five quantities | Median best discrepancy among profiled candidates | Coverage gate |
|---|---:|---:|---:|---|
{chr(10).join(rows)}

Coverage required>=30 matched queries per dataset, BOTH datasets, before ANY new
masked-query or route outcomes, including smoke. Five simultaneous2% relative
calipers: focal local-history deletion-change norm, complement pooled-change norm,
root-state perturbation norm, projected Key token replacement norm and projected
Value token replacement norm. The median discrepancy uses only queries whose
bounded treatment/control pools could be profiled, not all100 queries.
The best discrepancy is taken among candidates actually profiled up to the
first-matched-event stopping rule, not an exhaustive optimum over unprofiled events.

Reddit has only14/100 queries with the requisite structural treatment/control
under this locked20-event pool and two-swap design. Relaxing the2% calipers alone
therefore cannot reach the required30/100 coverage in this cohort/design.

This searches the next20 real visible events outside each endpoint's old window,
two root swaps (one per endpoint), first32 structurally ranked treatment and32
control pairs per eligible event. One selected B/T/C triplet per query, first
numeric eligible B with a match; best caliper discrepancy and fixed ID tie-breaks.
All original100 queries per dataset remain in coverage; unmatched cases are not
replaced. Calipers, pool size and ranking were fixed before feasibility data.

## What was controlled

Same target query, historical event B, semantic focal p, TGAT weights, outside
clock, total physical reuse count, root-window size and direct top membership of B.
Treatment crosses balance .5 with an absolute change>=.25. Control makes the same
number of swaps while preserving BOTH endpoint reuse counts. All five quantities
above are matched T versus C. Old-context path count/frequency and focal selection
are inherited from the prior experiment. No outcome/gradient sign/readout term or
prior cancellation label enters pair selection.

All root members are observed, visible incident events and lower computation is
native, but top membership is FORCED and may differ from recent-K's output. This
is an intervention on the sampler. It is not proof of an equivalent naturally
occurring history edit. Full message directions, content and lag values are not
identical; magnitude matching alone would not uniquely identify balance's causal
effect even if coverage and the effect test passed.

## What this result means

The previous balance property remains a positive new-query predictive candidate
with its original complete prediction gate failed (Reddit raw AUC.6403<.65).
This feasibility test does not reverse that result or add causal support. The
present bounded design's overlap of structural candidates AND comparable
perturbation magnitudes is insufficient if the coverage gate fails. It does not
establish universal impossibility, absence of a causal balance effect, or failure
of the previously demonstrated path-cancellation mechanism.

Synthetic redistribution of deletion deltas would change which activation routes
carry a perturbation without changing actual B-membership. We did not substitute
that different intervention to rescue this structural-property test. A separately
scoped future activation study would need its own meaning and controls.
{extra}
## Integrity and execution

-89/89 regression checks pass, including no full-query outcomes in preparation,
 semantic focal/B protection, strict calipers, visible memberships, endpoint-local
 descriptor assembly versus native joint sampling, and conditional measurement
 reconstruction on a manufactured fixture (not a dataset outcome).
-Both full100-query preparation jobs completed. Model weights and vendor code
 unchanged; zero GPU or TGAT training; actual CPU/RAM accounting retained.
-Global immutable lock records both coverage gates and selected pairs. Source,
 protocol, input and asset hashes plus actual source archives are preserved.
-Independent audit reconstructs ALL structural rankings/counts and matching
 arithmetic; natively checks each query's selected pair or the closest pair for
 its first profiled event when unmatched. Other candidates receive arithmetic
 checks rather than exhaustive native replay. Selected joint-descriptor numerical
 checks use1e-5; original network unmasked/full/clamp bounds remain1e-6/1e-5.
-This is an internal audit on examined cohorts and existing checkpoints, not
 a third-party or new-cohort replication. No temporal-specificity/novelty claim.

## Artifacts

-[Frozen protocol](PREREG_TGAT_BALANCE_INTERVENTION.md)
-[Analysis](results/tgat_balance_intervention_analysis.json), [independent audit](results/tgat_balance_intervention_audit.json)
-[Global decision/selection lock](results/tgat_balance_intervention_lock.json)
-[Coverage figure PNG](TGAT_BALANCE_INTERVENTION.png) / [PDF](TGAT_BALANCE_INTERVENTION.pdf)
-[Commands](runs/tgat_balance_intervention/command.sh), [audit source](runs/tgat_balance_intervention/audit.py), [run summary](runs/tgat_balance_intervention/run_summary.json)
-Per-dataset results/*_balance_intervention_plans.json and source archives preserve
 all query coverage, candidate descriptors, selected pairs and failure records.

Implementation: [balance_intervention.py](../../src/sampling_cliff/balance_intervention.py).
'''
for prefix in ('89','Both','Global','Independent','This','[','Per-'):
    text=text.replace('\n-'+prefix,'\n- '+prefix)
(BASE/'TGAT_BALANCE_INTERVENTION_REPORT.md').write_text(text)
fig,ax=plt.subplots(figsize=(6.8,4),constrained_layout=True)
datasets=list(a['datasets']);x=np.arange(len(datasets));width=.3
structural=[a['datasets'][d]['structurally_eligible_queries'] for d in datasets]
matched=[a['datasets'][d]['matched_queries'] for d in datasets]
b1=ax.bar(x-width/2,structural,width,label='Structural candidates',color='#879bab')
b2=ax.bar(x+width/2,matched,width,label='All five 2% calipers',color='#3478a6')
ax.bar_label(b1,padding=3);ax.bar_label(b2,padding=3)
ax.axhline(30,color='#a35436',linestyle='--',label='Prespecified coverage minimum')
ax.set_xticks(x,[d.title() for d in datasets]);ax.set_ylim(0,110)
ax.set(ylabel='Queries out of 100',title='TGAT balance intervention: matching feasibility')
ax.legend(fontsize=8,loc='upper right');ax.spines[['top','right']].set_visible(False)
for suffix in ('png','pdf'):fig.savefig(BASE/f'TGAT_BALANCE_INTERVENTION.{suffix}',dpi=220)

w,r=(a['datasets'][d] for d in ('wikipedia','reddit'))
note=f'''
## 31. When因果条件：真实事件采样替换的可行性审计（2026-10-15）

按用户授权推进跨端点复用均衡度的受控检验。复用上一轮各100个queries，同一B和语义
focal p，两端各换一个真实可见历史事件，总physical路径数固定。Treatment跨过balance=.5，
变化>=.25；control维持两端路径计数。五个变化幅度量同时匹配<=2%，每个事件最多32个
treatment和32个control候选；池为两端各20个窗口外近期可见事件。未使用原有或新路径
抵消结果、梯度符号或有符号读出挑选配对。

**结果：{verdict}。** Wiki/Reddit分别有{w['structurally_eligible_queries']}/100、
{r['structurally_eligible_queries']}/100 queries具备结构候选，但只有{w['matched_queries']}/100、
{r['matched_queries']}/100同时满足全部匹配条件；预定要求两边均>=30。
这表示该有界对照设计的可比性覆盖不足，不是balance无因果作用或原抵消机制不成立的证据。
未放宽calipers、扩候选池或用synthetic activation路由替代原始membership属性。

这是强制top sampler membership的实验，成员来自真实可见历史，底层原生重算；不能称为
未修改recent-K下的自然历史因果效应。之前When预测的正向信号及完整gate失败结论保持。
89项检查和独立结构/匹配算术/原生joint descriptor抽查通过，两个CPU准备任务完成。

报告：[均衡度受控干预可行性](explore_outputs/tgnn_mechanism_discovery/TGAT_BALANCE_INTERVENTION_REPORT.md)。
'''
handoff=ROOT/'RESEARCH_HANDOFF_ZH.md';old=handoff.read_text()
assert '## 31. When因果条件：' not in old
old='\n'.join(f'> 当前优先级：TGAT When。第31节完成真实事件采样替换的可行性审计：{verdict}；匹配覆盖与因果效应结论分开。' if line.startswith('> 当前优先级：') else line for line in old.split('\n'))
handoff.write_text(old+note)
readme=ROOT/'README.md';old=readme.read_text()
paragraph=f'''\n最新受控When步骤：两端各一次真实事件采样替换，在路径数固定、五项幅度<=2%匹配下，
Wiki/Reddit仅{w['matched_queries']}/100、{r['matched_queries']}/100 queries合格，{verdict}。
这是可行性结果，见[干预可行性报告](explore_outputs/tgnn_mechanism_discovery/TGAT_BALANCE_INTERVENTION_REPORT.md)。\n'''
readme.write_text(old.replace('# TGNN Mechanism Discovery\n','# TGNN Mechanism Discovery\n'+paragraph,1))
for filename,paragraph in (
    ('SCIENTIFIC_CHANGELOG.md',f'''\n## 2026-10-15: balance sampler-intervention feasibility\n\nFixed real-visible-event two-endpoint swaps, same total reuse/focal/B/direct mask;
five2% T/C magnitude calipers. Structural coverage={w['structurally_eligible_queries']}/{r['structurally_eligible_queries']}
of100 per set; matched coverage={w['matched_queries']}/{r['matched_queries']}, gate>=30 BOTH.
Decision:{a['primary_result']}. A bounded design result, not a negative causal
effect or mechanism refutation. No pool/caliper expansion or synthetic rescue.
89 checks and independent structural/matching/native spot audit pass. See
[report](TGAT_BALANCE_INTERVENTION_REPORT.md).\n'''),
    ('COMPARABILITY_REPORT.md','''\n## 2026-10-15: feasibility-gated endpoint-balance intervention\n\nExisting balance100+100 cohorts/checkpoints, not new query validation. Top root
memberships are forced among real visible past events; recursive lower states
recomputed natively. Same total physical count and focal B/p; first32 T/C per B,
next20 outside events/endpoint, fixed2% five-descriptor calipers, coverage>=30 EACH.
No effect outcomes if either coverage gate fails. Covariate matching cannot
establish isolation of message directions/content/lag even when it succeeds.
No raw-history natural-occurrence, generic TGNN, training-origin or novelty claim.
Preserve earlier predictive signal and its failed complete gate. See
[report](TGAT_BALANCE_INTERVENTION_REPORT.md).\n''')):
    path=BASE/filename;path.write_text(path.read_text()+paragraph)
print(verdict)
