"""Write the completed candidate report and append durable Chinese handoff notes."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / 'explore_outputs/tgnn_mechanism_discovery'
RESULTS = BASE / 'results'
RUN = BASE / 'runs/tgat_cancellation_balance'
analysis = json.loads((RESULTS / 'tgat_cancellation_balance_analysis.json').read_text())
audit = json.loads((RESULTS / 'tgat_cancellation_balance_audit.json').read_text())
models = json.loads((RESULTS / 'tgat_cancellation_balance_models.json').read_text())
assert audit['status'] == 'PASS'
passed = analysis['replicated_condition']
decision = 'PASSES' if passed else 'FAILS'


def interval(record, key='mean', ci='bootstrap_95_interval', digits=4):
    value = record[key]
    bounds = record[ci]
    return f'{value:.{digits}f} [{bounds[0]:.{digits}f}, {bounds[1]:.{digits}f}]'


rows, raw_rows, coverage, brier = [], [], [], []
for dataset, row in analysis['datasets'].items():
    auc = interval(row['auc']['score'], 'auc', 'cluster_bootstrap_95_interval')
    improve = interval(row['brier_improvement'])
    rows.append(f"| {dataset.title()} | {auc} | {improve} | {'Pass' if row['condition_gate'] else 'Fail'} |")
    raw_rows.append(f"| {dataset.title()} | {interval(row['groups']['low'])} | {interval(row['groups']['high'])} |")
    exact = row['exact_cancellation']
    detail = audit['datasets'][dataset]
    coverage.append(f"- {dataset.title()}: {exact['qualified_contexts']}/100 queries have qualified old-context cancellation; "
                    f"{exact['qualified_events']}/{exact['eligible_events']} eligible event-query readouts qualify. "
                    f"Low/high score groups cover {row['groups']['low']['context_count']}/"
                    f"{row['groups']['high']['context_count']} queries (a query can contribute to both). "
                    f"Prior inventory: {detail['prior_artifacts_checked']} files; excluded "
                    f"{detail['excluded_contexts']} contexts/{detail['excluded_targets']} targets.")
    brier.append(f"| {dataset.title()} | {row['brier']['baseline']['mean']:.6f} | "
                 f"{row['brier']['with_balance']['mean']:.6f} | "
                 f"{row['auc']['baseline']['auc']:.4f} / {row['auc']['with_balance']['auc']:.4f} |")

coefficient = models['models']['with_balance']['coefficients'][-1]
lead = ('The preselected positive endpoint-balance property passes both datasets at the frozen prediction gate.'
        if passed else 'The preselected positive endpoint-balance property does not pass the two-dataset prediction gate. '
        'Retain any positive association separately from the failed reliability criterion; do not invert the score or try another property in this run.')
text = f'''# Can endpoint-balanced history reuse predict strong cancellation?

2026-10-15. **Fixed positive condition: {decision}.** New Wikipedia/Reddit100+100
query contexts, original frozen TGAT checkpoints. Candidate-only non-training experiment.

{lead}

## Hypothesis and primary held-out result

For historical event B, count physical first-layer packets containing B on the
target's two endpoints, n0/n1. The single score is 2min(n0,n1)/(n0+n1). Direction
is fixed positive: more balanced reuse predicts more cancellation. Count each
physical packet once, never split Key/Value into two independent histories.
Fixed groups are low<.5 and high>=.5; no new-set quantiles or threshold tuning.

| New query set | Positive balance-score AUROC [95% query bootstrap CI] | Brier improvement from adding balance [95% paired CI] | Fixed condition gate |
|---|---:|---:|---|
{chr(10).join(rows)}

Gate required causal-existence replication, >=20 eligible queries in each fixed
group, positive score AUROC>=.65 with lower CI>.50, paired Brier-improvement lower
CI>0, and positive development-fitted coefficient, on BOTH datasets. Its thresholds
were fixed before development fitting and all new outcomes. Failure of any part
is a failed condition gate. No inverse-score rescue or alternate-property search.

Both new sets show positive discrimination beyond chance and positive incremental
Brier improvement beyond the fixed controls. The only unmet component is Reddit's
raw-score AUROC0.6403, below the prespecified0.65. Its combined diagnostic-model
AUROC0.6720 is reported separately and cannot substitute for the raw-score gate.
This supports an initial predictive historical-property candidate, with the
declared two-dataset reliability criterion still unfulfilled.

| New query set | Low-balance query-weighted cancellation rate [95% CI] | High-balance rate [95% CI] |
|---|---:|---:|
{chr(10).join(raw_rows)}

## Comparison and interpretation

Two logistic diagnostics were fitted only on the original extensively examined
exact-cancellation100+100 development queries: four existing controls versus
those controls plus balance. Controls are path count, pair frequency and normalized
focal/complement local-deletion-change budgets. Query weights sum to one, pooled
development-only weighted standardization, L2=.01,2000 steps of .1, unpenalized
intercept. Frozen standardized balance coefficient={coefficient:.6f}. No tuning.

| Held-out set | Controls Brier | Controls+balance Brier | Controls / controls+balance AUROC |
|---|---:|---:|---:|
{chr(10).join(brier)}

The raw balance score uses pre-deletion sampler membership and endpoint identity,
with no full masked logit, gradient, route effect or B-dependent readout projection.
The full evaluation procedure is model-assisted: eligibility/focal p use a local
first-layer deletion change, and fitted controls include local budgets. Thus this
is not a wholly raw-history-only predictor. A successful association would still
not establish a causal history condition, training origin, temporal specificity,
architectural generality or novelty over existing neural path cancellation.

Motivation came from different role-dependent readouts; endpoint balance is an
unproven structural proxy. Counts do not encode the signs of actual path readouts.
The earlier positive surrounding-overlap hypothesis remains failed.

## Label and coverage

Primary labels use the original NONLINEAR TGAT old context and unchanged exact
physical-packet criterion: >=2 packets/stable focal; ep/ec opposite and both
abs>=.01; recursive blocking gain AND complete deletion-effect blocking gain>=.01.
This is not just opposite gradient terms or cancellation in an affine surrogate.
Unmasked computation is identical across within-context route interventions.
The forced new context is retained as a secondary context-modulation readout.

{chr(10).join(coverage)}

Selections retain the original SHA256 structural priority in the last15% positive
query frame, recentK10, no-backfill and targeted retained-event panel from the
existing gate-clock planner. This is not the whole receptive field/all events.
All100 cases per dataset remain; no score quota or outcome-based replacement.
New targets/context nodes exclude every prior dataset-specific selection and
query-bearing artifact; other endpoints and historical events can still overlap.
These are new queries on existing datasets/checkpoints, not future-time/new-model
generalization. Query-cluster10000-bootstrap intervals (seed20261015) remain
descriptive because cross-query histories can be dependent. AUROC pools eligible
event-query pairs; Brier and group rates give each nonempty query equal weight.

## Integrity and execution

-84/84 regression checks pass, including no full-deletion outcome access during
 feature preparation, physical-packet counting and query exclusion metadata.
-Both datasets' features, groups and model predictions were saved and globally
 locked before ANY new full-query masked/route outcome, including smoke.
-All4 smoke cases repeat exactly in final100+100. Native full/frozen/route clamp
 errors meet unchanged1e-6 unmasked/1e-5 native bounds.
-Independent audit reconstructs every old-context packet membership from native
 unmasked inference; checks raw d0/dp/dc/da labels for both contexts; independently
 refits the diagnostic models and recomputes AUC via ranks, query bootstrap,
 Brier/group rates and gates; validates source/asset/inventory hashes. PASS.
-One preparation submission requesting6GiB was rejected before any job started
 because Slurm advertises placeholder RealMemory=1MiB. Requests then followed the
 existing no-memory-request convention; actual MaxRSS is recorded. No scientific
 rule, selection or outcome was changed. See submission_note.txt and accounting.
-4 single-compute-thread CPU jobs, zero GPU/TGAT training/vendor changes. Actual
 branch and dirty source bytes are archived; HEAD alone is not the full anchor.
 This is an internal repository audit, not a third-party reproduction.

## Artifacts

-[Frozen protocol](PREREG_TGAT_CANCELLATION_BALANCE.md)
-[Analysis](results/tgat_cancellation_balance_analysis.json), [independent audit](results/tgat_cancellation_balance_audit.json)
-[Global prediction lock](results/tgat_cancellation_balance_lock.json), [frozen models](results/tgat_cancellation_balance_models.json)
-[Figure PNG](TGAT_CANCELLATION_BALANCE.png) / [PDF](TGAT_CANCELLATION_BALANCE.pdf)
-[Commands](runs/tgat_cancellation_balance/command.sh), [audit source](runs/tgat_cancellation_balance/audit.py), [run summary](runs/tgat_cancellation_balance/run_summary.json)
-Per-dataset results/*_cancellation_balance_{{selection,features,smoke2,outcomes}}.json;
 source archives beside features. All raw8-way/p/c/all effects retained.

Implementation: [cancellation_balance.py](../../src/sampling_cliff/cancellation_balance.py).
'''
# Markdown bullets need a space after '-'.
text = text.replace('\n+-', '\n-')
text = text.replace('\n-[', '\n- [').replace('\n-84', '\n- 84').replace('\n-Both', '\n- Both').replace('\n-All4', '\n- All 4').replace('\n-Independent', '\n- Independent').replace('\n-One ', '\n- One ').replace('\n-4 ', '\n- 4 ').replace('\n-Per-', '\n- Per-')
(BASE / 'TGAT_CANCELLATION_BALANCE_REPORT.md').write_text(text)

wiki, reddit = (analysis['datasets'][d] for d in ('wikipedia', 'reddit'))
verdict = '通过两数据集预定条件门槛' if passed else '未通过两数据集预定条件门槛'
note = f'''
## 30. When：跨预测端点的历史复用均衡度（2026-10-15）

按用户“进行下一步”的授权，优先检验一个新的When候选：同一历史事件在目标两端
physical packets中的复用越均衡，越容易强抵消。只选一个固定正向分数
2min(n0,n1)/(n0+n1)，固定high>=.5；不使用完整删除结果、梯度或带符号路径读出作为特征。
沿用原非线性TGAT、原qualified定义、focal路径及四个对照，旧100+100拟合两个小型
logistic诊断，随后锁定新100+100 contexts的全部特征和预测再测结果。

**结果：{verdict}。** Wiki/Reddit原始正向score AUROC分别为
{interval(wiki['auc']['score'], 'auc', 'cluster_bootstrap_95_interval')} /
{interval(reddit['auc']['score'], 'auc', 'cluster_bootstrap_95_interval')}；加入balance的Brier改善为
{interval(wiki['brier_improvement'])} / {interval(reddit['brier_improvement'])}。
开发集标准化balance系数{coefficient:.6f}，所有规则先于新结果锁定，无反转分数或换属性救援。
两边都有正向区分信号且在固定对照之外改善Brier；唯一未达项是Reddit原始score
AUROC=.6403<.65。它是初步预测候选，尚未达到预定的两数据集可靠性门槛。

原抵消机制在新queries中有{wiki['exact_cancellation']['qualified_contexts']}/100、
{reddit['exact_cancellation']['qualified_contexts']}/100出现；这与When条件门槛分开判断。
Score本身是采样路径结构属性，但focal选择和预算对照使用局部一层删除，因此完整流程
仍是model-assisted；关联不等于因果条件，更不解释训练起源或证明TGNN特有性/新颖性。
此前overlap失败保持。84项检查、全部新query原生membership重建、独立拟合及统计审计通过。

报告：[跨端点复用条件实验](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_BALANCE_REPORT.md)。
'''
handoff = ROOT / 'RESEARCH_HANDOFF_ZH.md'
old = handoff.read_text()
assert '## 30. When：跨预测端点的历史复用均衡度' not in old
old = '\n'.join(
    f'> 当前优先级：TGAT When。第30节完成跨预测端点复用均衡度的新100+100案例预测检验，{verdict}；原抵消机制证据、发生条件预测及训练起源分开判断。'
    if line.startswith('> 当前优先级：') else line for line in old.split('\n'))
old = old.replace(
    '| When：哪些未见历史会发生强抵消？ | 尚无可靠的简洁历史属性规则；预定正向历史重叠指标失败。此前 message contrast 能预测重组强弱，不等于解决抵消的发生条件。 |',
    f'| When：哪些未见历史会发生强抵消？ | 第30节新检验跨端点复用均衡度，{verdict}；此前正向历史重叠指标失败。此前 message contrast 预测重组强弱，与抵消条件分开。 |')
handoff.write_text(old + note)
readme = ROOT / 'README.md'
old = readme.read_text()
para = f'''\n最新完成When候选的新100+100案例检验：跨预测端点的历史复用均衡度{verdict}，
正向score AUROC={wiki['auc']['score']['auc']:.4f}/{reddit['auc']['score']['auc']:.4f}。
原始抵消机制复现与发生条件预测分开报告，见
[跨端点复用条件报告](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_BALANCE_REPORT.md)。\n'''
old = old.replace('当前聚焦 TGAT 的 Why。', '此前聚焦 TGAT 的 Why。', 1)
readme.write_text(old.replace('# TGNN Mechanism Discovery\n', '# TGNN Mechanism Discovery\n' + para, 1))
for filename, body in (
    ('SCIENTIFIC_CHANGELOG.md', f'''\n## 2026-10-15: prospective endpoint-reuse balance condition\n\nOne fixed positive structural candidate after failed overlap; new100+100 contexts,
same exact nonlinear label/control/focal procedure. Result:{verdict}; score
AUROC={wiki['auc']['score']['auc']:.4f}/{reddit['auc']['score']['auc']:.4f}. Original mechanism
replication is separate. No score reversal, feature search or training.84 checks
and independent fit/label/membership/statistical audit pass. See
[report](TGAT_CANCELLATION_BALANCE_REPORT.md).\n'''),
    ('COMPARABILITY_REPORT.md', '''\n## 2026-10-15: endpoint-balanced reuse, prospective condition\n\nOriginal checkpoints, positive query frame, K10, targeted retained-event panel,
no-backfill, stable focal and .01 nonlinear exact qualification retained. This
changes one positive historical-property hypothesis, not the mechanism or labels.
Two frozen small logistic diagnostics fit on original exact100+100 development;
new100+100 contexts/targets exclude every prior query-bearing dataset artifact.
Node/history overlap can remain; no future-time/new-model/general-TGNN claim.
Raw balance uses sampled memberships; full eligibility and controls remain
model-assisted. AUC pools eligible events with query-cluster uncertainty; Brier
and group rates are query-weighted. Source-locked actual working-tree bytes
archive the dirty anchor. No new SOTA/causal-condition/novelty claim. See
[report](TGAT_CANCELLATION_BALANCE_REPORT.md).\n''')):
    p = BASE / filename
    p.write_text(p.read_text() + body)
print(f'Wrote report and durable notes. Replicated condition: {passed}')
