from pathlib import Path
import json

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/'results'
a=json.loads((RESULTS/'tgat_cancellation_channels_analysis.json').read_text())
audit=json.loads((RESULTS/'tgat_cancellation_channels_audit.json').read_text())

def pp(record):
    lo,hi=record['bootstrap_95_interval']
    return f"{record['mean']*100:+.1f} [{lo*100:+.1f},{hi*100:+.1f}]"

def pct(record):
    if record['mean'] is None:return 'N/A'
    lo,hi=record['bootstrap_95_interval']
    return f"{record['mean']*100:.1f}% [{lo*100:.1f},{hi*100:.1f}]"

lines=['# Why TGAT history paths cancel: top attention, Value and root bypass',
'','2026-10-15. Candidate-only controlled mechanism experiment. Original two-layer TGAT checkpoints, Wikipedia/Reddit, K=10. No training or vendor edits.',
'','## What was actually separated',
'', 'The same deleted event B can change several lower-layer history representations. As before, choose one physical packet p using its local change norm before top outcomes; c contains all the other effective packets. Measure exact deletion effects with p, c or both changing.',
'', 'This experiment separates how the TOP aggregation layer uses those changed histories:',
'', '- **W:** top attention distributions from query/keys.',
'- **V:** projected neighbor Value content.',
'- **R:** root state in the attention residual and merger. Root-to-query belongs to W.',
'', 'All 8 combinations are saved. “Attention fixed” allows V and R changes while W stays fixed. “Attention only” allows W changes while V and R stay fixed. Value-only and root-only arms prevent root bypass from being mislabeled as Value content.',
'', '**Important scope:** lower-layer attention still recomputes normally. Freezing the TOP weights does not freeze every softmax in the recursive model. This does not isolate learned weights, root LayerNorm versus merger, or each decoder nonlinearity individually.',
'', 'The frozen reference deletes B directly at the top but holds lower histories fixed. Thus direct removal/support renormalization is identical across arms; weights are not copied from an unmasked distribution containing B. For an ancestor-only B, the reference equals the unmasked top distribution. The vendor’s all-masked behavior is preserved.',
'', '## Main results on independent new queries',
'', 'Each dataset has 100 development queries reused from the preceding new-query study and another 100 newly selected queries. New contexts/targets exclude all previous selected contexts/targets and inherited exclusions. Histories/endpoints can still overlap, and checkpoints/test-time frame are unchanged.',
'', '| New set | Arm | Qualified readouts / eligible | Queries with cancellation | Query-weighted rate [95% CI] | Retention of full-model positives [95% CI] |',
'|---|---|---:|---:|---|---|']
for d in ('wikipedia','reddit'):
    for arm in ('full','fixed_attention','attention_only','value_only','root_only','attention_value','attention_root','direct_only'):
        s=a['datasets'][d]['replication']['old']['arms'][arm]
        lines.append(f"| {d} | {arm} | {s['qualified_events']}/{s['eligible_events']} | {s['qualified_queries']}/100 | {pct(s['rate'])} | {pct(s['retention'])} |")
lines += ['', 'Rates average the qualified fraction inside each eligible query, then average queries. Retention instead uses full-model qualifying readouts inside each query, then averages only queries with a full-model positive. It is not a fraction of model influence and is not pooled readout prevalence.',
'', 'A qualified cancellation requires >=2 physical history packets and a stable focal; isolated indirect effects oppose each other with absolute magnitude >=.01 logit each; blocking one group increases both indirect-effect magnitude and COMPLETE deletion-effect magnitude by >=.01. These thresholds were unchanged.',
'', '## Frozen decision gates', '', '| Criterion | Replicated in development AND new queries on BOTH datasets? |', '|---|---|']
for arm,passed in a['replicated_existence_gates'].items():
    lines.append(f'| {arm}: >=10 qualifying queries/set | {"PASS" if passed else "FAIL"} |')
lines.append(f'| Substantial fixed-attention retention: >=30 full-positive queries, mean>=50%, lower CI>30% | {"PASS" if a["replicated_substantial_fixed_attention_retention"] else "FAIL"} |')
lines += ['', 'The fixed-attention existence gate tests whether top attention reweighting is required for every observed cancellation. Passing falsifies that universal requirement; it does not prove that W is irrelevant in any individual full-model case.',
'', '| Set | Fixed-attention minus attention-only retention [paired 95% CI] |', '|---|---|']
for d in ('wikipedia','reddit'):
    for split in ('development','replication'):
        lines.append(f"| {d} / {split} | {pp(a['datasets'][d][split]['old']['fixed_attention_minus_attention_only_retention'])} percentage points |")
lines += ['', 'Higher retention is supported consistently only if the paired lower interval is >0 in every dataset/set. Frozen verdict: **'+str(a['fixed_attention_retention_consistently_higher_than_attention_only'])+'**. Neither a high retention nor a significant contrast is a unique causal contribution percentage.',
'', '## Development results', '', '| Set | Arm | Qualified readouts | Qualifying queries | Rate [95% CI] | Retention [95% CI] |', '|---|---|---:|---:|---|---|']
for d in ('wikipedia','reddit'):
    for arm in ('full','fixed_attention','attention_only','value_only','root_only'):
        s=a['datasets'][d]['development']['old']['arms'][arm]
        lines.append(f"| {d} | {arm} | {s['qualified_events']} | {s['qualified_queries']} | {pct(s['rate'])} | {pct(s['retention'])} |")
lines += ['', '## Exact examples', '', 'Illustrations below are selected AFTER outcomes, not prediction successes: first new-query old-context full-positive readout that remains qualified with top attention fixed, in locked query/event order.',
'', '| Dataset / query / B | Arm | Direct-only d0 | Only focal dp | Only complement dc | All packets da | Indirect ep / ec |', '|---|---|---:|---:|---:|---:|---|']
for d in ('wikipedia','reddit'):
    out=json.loads((RESULTS/f'{d}_cancellation_channels_replication_outcomes.json').read_text())
    example=next(((c['target_event_id'],key,r) for c in out['cases'] for key,r in c['contexts']['old'].items()
                  if r['cells']['7']['qualified'] and r['cells']['6']['qualified']),None)
    if example:
        q,b,r=example
        for arm,bits in [('full','7'),('fixed_attention','6'),('attention_only','1'),('value_only','2'),('root_only','4')]:
            v=r['cells'][bits]
            lines.append(f"| {d}/{q}/{b} | {arm} | {v['d0']:+.5f} | {v['dp']:+.5f} | {v['dc']:+.5f} | {v['da']:+.5f} | {v['ep']:+.5f} / {v['ec']:+.5f} |")
lines += ['', 'd=unmasked logit−intervened deleted logit. ep=dp−d0,ec=dc−d0,ea=da−d0. All interventions preserve the same unmasked prediction within a context. Exact nonlinear path interaction is J=ea−ep−ec; opposing isolated effects alone do not imply their arithmetic sum equals the combined effect.',
'', '## Sampling modulation and alternate context', '', '| New set | Arm | Forced-new-context rate [95% CI] | Queries where sampling changes cancellation |', '|---|---|---|---:|']
for d in ('wikipedia','reddit'):
    s=a['datasets'][d]['replication']
    for arm in ('full','fixed_attention','attention_only','value_only','root_only'):
        lines.append(f"| {d} | {arm} | {pct(s['new']['arms'][arm]['rate'])} | {s['old']['sampling_modulation'][arm]['queries']}/100 |")
lines += ['', 'Sampling modulation means old/new qualified labels differ AND recursive-gain changes by >=.01 for the same B/focal. Contexts use the same timestamp and ordinary forced admission. No temporal-specific mechanism is established, and no predeclared prevalence/modulation gate is added after outcomes.',
'', '## Channel interactions', '', 'For ea (all physical packets changing), exact W/V/R factorial singleton, pair and triple terms are saved for EVERY readout; they reconstruct every channel cell exactly. These are conditional finite differences, not unique independent causes. Signed/absolute descriptive medians and p90 are in the analysis JSON; all raw terms remain available.',
'', '## Validation and limitations', '', '- All 71 regression tests pass, including channel isolation, native hooks, all-masked behavior and factorial inversion.',
'- Every full-deletion readout in BOTH contexts is checked against native no-backfill inference. Development full physical effects additionally reproduce the archived study.',
'- First three panel readouts in every query/context independently run native module hooks for focal/complement/all, across ALL8 channel cells. Smoke2 exactly repeats full-run first two cases.',
'- Independent audit verifies raw algebra/labels, paths/focal choice, exclusions and SHA256 selection order, query-bootstrap intervals, full replay, archive/source/asset hashes and gates. Status: **'+audit['status']+'**.',
'- Both datasets/sets and protocol/source/assets were globally locked before any channel outcome. No outcome-dependent case replacement, route search, hypothesis reversal, model training or classifier fitting.',
'- Internal hybrid activations need not correspond to naturally reachable histories. Fixed-attention survival supports a top-layer mechanism distinction, not a new law or all-TGNN generalization.',
'- The previous positive-overlap “when” condition remains FAILED. This experiment does not validate an advance predictor of cancellation.',
'', '## Artifacts', '', '- [Protocol](PREREG_TGAT_CANCELLATION_CHANNELS.md)', '- [Figure PNG](TGAT_CANCELLATION_CHANNELS.png) / [PDF](TGAT_CANCELLATION_CHANNELS.pdf)',
'- [Analysis](results/tgat_cancellation_channels_analysis.json)', '- [Independent audit](results/tgat_cancellation_channels_audit.json)', '- [Commands](runs/tgat_cancellation_channels/command.sh)', '- [Tests](runs/tgat_cancellation_channels/tests.txt)',
'- [Global lock](results/tgat_cancellation_channels_lock.json)', '- Raw plans, source archives, smoke and full outcomes: `results/{dataset}_cancellation_channels_*`.', '']
intro=['## Main finding in plain language', '',
'Top attention reweighting is not required for a substantial subset of the observed cancellations under these controlled interventions. On the independent new queries, fixed-attention retention is **68.2% [61.8,74.2] on Wikipedia and 62.3% [53.8,70.9] on Reddit**. Attention-only retention is **23.0% [17.5,28.7] and 15.4% [9.8,21.5]**. Fixed-attention retention is higher by paired contrasts in every development/new dataset set.', '',
'Value-only retention is 32.8%/12.6%; root-bypass-only retention is 4.8%/3.0%. Thus the V+R fixed-attention result should not be renamed a Value-only mechanism. Multiple channel combinations can generate cancellation, and attention-only cancellation also exists. The result localizes an important distinction in TOP consumption of history; it does not yet explain all learned sign directions or predict when cancellation will occur.', '',
'These percentages describe retention of a thresholded behavior on event–query readouts, averaged within query. They are NOT additive causal contributions. Turning channels off can also create new qualified cases, so raw counts and full-positive retention are separately shown below.', '']
pos=lines.index('## What was actually separated')
lines[pos:pos]=intro
description=['## Descriptive physical-path composition', '',
'This breakdown of the specified cells is descriptive, not an extra preregistered gate. If V+R qualifies but neither singleton qualifies, the combination is needed under this threshold; that does NOT by itself establish a large nonlinear interaction.', '',
'| New set | Fixed-attention positives | Focal is root | Also Value-only positive | Also root-only positive | Neither singleton qualifies | Full-positive intersection / same orientation |',
'|---|---:|---:|---:|---:|---:|---|']
for d in ('wikipedia','reddit'):
    out=json.loads((RESULTS/f'{d}_cancellation_channels_replication_outcomes.json').read_text())
    rows=[r for c in out['cases'] for r in c['contexts']['old'].values() if r['cells']['6']['qualified']]
    both=[r for r in rows if r['cells']['7']['qualified']]
    same=sum(r['cells']['6']['ep']*r['cells']['7']['ep']>0 for r in both)
    description.append(f"| {d} | {len(rows)} | {sum(r['focal_is_root'] for r in rows)} | {sum(r['cells']['2']['qualified'] for r in rows)} | {sum(r['cells']['4']['qualified'] for r in rows)} | {sum(not r['cells']['2']['qualified'] and not r['cells']['4']['qualified'] for r in rows)} | {len(both)} / {same} |")
description+=['', 'Same orientation means the focal indirect effect has the same sign with W fixed as in the full model; since both qualify, the complement opposes it in both. Counts are pooled readouts and are not the query-weighted retention percentages above.', '']
pos=lines.index('## Channel interactions')
lines[pos:pos]=description
pos=lines.index('## Validation and limitations')
extra=['| New set | Exact channel finite difference | Median absolute magnitude | Absolute p90 |', '|---|---|---:|---:|']
for d in ('wikipedia','reddit'):
    for bits,name in [('1','W'),('2','V'),('4','R'),('3','W×V'),('5','W×R'),('6','V×R'),('7','W×V×R')]:
        f=a['datasets'][d]['replication']['old']['factorial_ea_logit_descriptive'][bits]
        extra.append(f"| {d} | {name} | {f['median_absolute']:.6f} | {f['absolute_p90']:.6f} |")
extra+=['', 'Magnitude distributions are descriptive and readout-weighted. Medians of absolute interaction terms do not establish their absence; sizeable tail interactions remain. They do not say whether opposition first arises in LayerNorm, merger or decoder.', '']
lines[pos:pos]=extra
(BASE/'TGAT_CANCELLATION_CHANNELS_REPORT.md').write_text('\n'.join(lines))
