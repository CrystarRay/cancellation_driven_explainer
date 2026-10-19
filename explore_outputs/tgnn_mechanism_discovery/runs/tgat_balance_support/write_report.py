from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[4];BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
a=json.loads((BASE/'results/tgat_balance_support_analysis.json').read_text())
assert json.loads((BASE/'results/tgat_balance_support_audit.json').read_text())['status']=='PASS'
rows=[]
secondary=[]
for name,s in a['datasets'].items():
    effect=s.get('primary',{});ci=effect.get('bootstrap_95_interval')
    result=f"{effect['mean']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else 'not run'
    rows.append(f"| {name.title()} | {s['screened_queries']} | {s['structurally_eligible_queries']} | {s['enrolled_queries']} | {result} |")
    if 'readout_dependence' in s:
        loss=s['readout_dependence'];lo,hi=loss['bootstrap_95_interval']
        secondary.append(f"| {name.title()} | {s['actual_affine_C_contrast']['mean']:.4f} | {s['unified_affine_C_contrast']['mean']:.4f} | {loss['mean']:.4f} [{lo:.4f}, {hi:.4f}] |")
text=f'''# Endpoint balance: a prospectively recruited manipulable subpopulation

2026-10-15. Primary result: **{a['primary_result']}**. Common-readout secondary result:
**{a['secondary_result']}**. Candidate-only evidence on the original two frozen TGAT checkpoints.

| Dataset | New contexts screened | Structural candidates | Enrolled matched queries | Oriented qualification contrast [95% query bootstrap] |
|---|---:|---:|---:|---|
{chr(10).join(rows)}

The nonlinear primary gate fails on both datasets: Wikipedia's lower interval
touches zero, while Reddit's mean is negative. Endpoint count balance is not
established as a reliable nonlinear control condition by this experiment.

The original100-query feasibility failure remains unchanged. This new experiment
explicitly targets the manipulable subpopulation: new context/target inventory,
fixed SHA priority, maximum1500 contexts or60 admissions. It does not estimate
an unconditional population effect or repair the old coverage result. Wikipedia
has only390 unused candidate contexts left under the fixed exclusions.

The original two-endpoint real-visible-event swaps,20-member pools,32 ranked pairs
and five simultaneous2% calipers were kept. Treatment changes endpoint count
balance across.5 by at least.25; control preserves both counts. B, semantic focal
p, total physical count, direct B mask, model, clock and window size are fixed.
The global lock precedes all new full-query/path outcomes. One B/T/C per query;
no pairing by outcome, gradient sign or signed readout. The estimand is
sign(balance_T-balance_old)*(qualified_T-qualified_C). Passing requires mean>=.05
and bootstrap95% lower>0 on BOTH datasets, with>=30 enrolled each.10000 whole-query
draws, seed20261015; dependence through shared histories is not removed.

Root members are observed real events, but top sampler membership is forced.
All five calipers match magnitudes, not complete directions/content. Therefore
even a positive result would support a controlled sampler association in this
subpopulation, not uniquely identify a causal count-balance law or a naturally
occurring history edit.

The separately frozen secondary test uses the OLD focal effective readout unit
as one common direction for all physical packets and contexts, retaining each
coefficient norm. It compares the actual versus unified affine endpoint
cancellation contrast. It is a conditional affine diagnostic and cannot rescue
the exact nonlinear primary gate or establish a training origin.

| Dataset | Actual affine C contrast | Unified-readout C contrast | Paired loss [95% query bootstrap] |
|---|---:|---:|---:|
{chr(10).join(secondary)}

The separately frozen secondary gate passes on both datasets: count-balance
changes have a positive conditional affine endpoint-cancellation contrast, and
unifying readout directions reduces that contrast. This is positive controlled
evidence of readout-direction dependence within the declared matched subset,
despite failure of the stronger exact nonlinear qualification claim.

## Independent integrity checks

92 regression checks; complete recruitment-ledger, queue/inventory, structural
ranking and matching-arithmetic audit; native joint-descriptor checks for all
enrolled pairs and fixed failed-case spots. Outcome arms, if enabled, replay
native top-input clamps, raw label arithmetic, common-direction norm controls,
smoke repeat and all frozen statistics. Code, inputs/checkpoints and protocol
have hashes and actual source archives. No training, GPU or vendor edits.

## Evidence

- [Frozen protocol](PREREG_TGAT_BALANCE_SUPPORT.md)
- [Analysis](results/tgat_balance_support_analysis.json), [audit](results/tgat_balance_support_audit.json)
- [Global lock](results/tgat_balance_support_lock.json)
- [Command](runs/tgat_balance_support/command.sh), [independent audit source](runs/tgat_balance_support/audit.py)
- [Run summary](runs/tgat_balance_support/run_summary.json)
- [Figure PNG](TGAT_BALANCE_SUPPORT.png), [PDF](TGAT_BALANCE_SUPPORT.pdf)
'''
(BASE/'TGAT_BALANCE_SUPPORT_REPORT.md').write_text(text)
fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
labels=[n.title() for n in a['datasets']];values=list(a['datasets'].values())
axes[0].bar(labels,[d['enrolled_queries']/d['screened_queries'] for d in values]);axes[0].set(ylabel='Admission fraction',title='Fixed matching rules; new screening')
for i,s in enumerate(values):
    if 'primary' in s:
        m=s['primary']['mean'];lo,hi=s['primary']['bootstrap_95_interval']
        axes[1].errorbar(i,m,yerr=np.array([[m-lo],[hi-m]]),fmt='o',capsize=4)
        m=s['readout_dependence']['mean'];lo,hi=s['readout_dependence']['bootstrap_95_interval']
        axes[2].errorbar(i,m,yerr=np.array([[m-lo],[hi-m]]),fmt='o',capsize=4)
axes[1].axhline(0,color='grey',lw=1);axes[1].axhline(.05,color='grey',ls=':',lw=1)
axes[1].set(xticks=range(len(labels)),xticklabels=labels,ylabel='Oriented qualification contrast',title='Exact nonlinear primary outcome')
axes[2].axhline(0,color='grey',lw=1)
axes[2].set(xticks=range(len(labels)),xticklabels=labels,ylabel='Actual minus unified C contrast',title='Conditional affine readout dependence')
for ext in ('png','pdf'):fig.savefig(BASE/f'TGAT_BALANCE_SUPPORT.{ext}',dpi=180)
