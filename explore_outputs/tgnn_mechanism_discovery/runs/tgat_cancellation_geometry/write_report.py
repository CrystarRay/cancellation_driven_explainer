from pathlib import Path
import json

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/'results'
a=json.loads((RESULTS/'tgat_cancellation_geometry_analysis.json').read_text())
audit=json.loads((RESULTS/'tgat_cancellation_geometry_audit.json').read_text())
proof=json.loads((RESULTS/'tgat_cancellation_geometry_coefficient_audit.json').read_text())

def pct(r):
    if r['mean'] is None:return 'N/A'
    lo,hi=r['bootstrap_95_interval']
    return f"{100*r['mean']:.1f}% [{100*lo:.1f},{100*hi:.1f}]"

def num(r):
    if r['mean'] is None:return 'N/A'
    lo,hi=r['bootstrap_95_interval']
    return f"{r['mean']:+.3f} [{lo:+.3f},{hi:+.3f}]"

lines=['# Why historical paths oppose: content directions versus effective readout directions', '',
'2026-10-15. Candidate-only conditional mechanism study, original frozen two-layer TGAT/K10 Wikipedia/Reddit checkpoints. Existing400 queries; no training, vendor change, TGN experiment, new cohort or novelty claim.', '',
'## Main finding', '',
'**Different effective readout directions can sustain much of the same opposing historical influence even when all history changes point in one common direction.** With the prespecified focal direction, same-history qualified oriented retention is **58.9% [51.9,65.9] on Wikipedia and 58.5% [49.2,67.8] on Reddit**, in the existing replication cohorts. Unifying readout directions instead retains **28.5% [22.3,35.2] /36.3% [27.0,46.1]**.', '',
'The threshold-free opposing-sign retention is **64.0%/63.3%** with same history direction, versus **32.6%/43.4%** with same readout direction. Thus the difference is not merely a result of falling below the .01 qualification threshold. Projection magnitudes are separately reported; fixed vector norms do not imply fixed scalar effects.', '',
'This supports a concrete conditional explanation: the same event changes several first-layer history packets, and the trained, role-dependent effective readouts can map the same-direction history change to opposite score directions. Different history-change directions also sustain cancellation in a smaller subset. Neither factor is uniquely or universally necessary, and learning those directions remains unexplained.', '',
'## What was held fixed and changed', '',
'Reuse the same400 prior queries:100 development and100 named existing-replication queries per dataset, same retained-event panels, focal p/complement c, no-backfill, direct mask, and fixed-clock old/new root samples. Both cohorts have examined previous labels; these are new intervention outcomes on existing cases, not a newly selected prospective validation cohort.', '',
'Use the previously validated fixed-TOP-attention + fixed top LayerNorm statistics/merger-ReLU/decoder-ReLU reference. Lower historical computation stays native. The comparison is within this conditional affine mechanism, not the original globally nonlinear network.', '',
'For each physical packet j in the SHARED first-layer encoder space, record its historical deletion change delta_j and its exact effective readout vector a_j. Its scalar indirect effect is a_j·delta_j. Root packets enter the raw-query residual and merger; neighbor packets enter Value projection, head weighting and output projection. Both endpoints use the same encoder feature coordinates, so these vectors can be compared before their role-specific transformations.', '',
'| Cell | History changes | Effective readouts | Individual L2 magnitudes |', '|---|---|---|---|',
'| actual | Original directions | Original directions | Original |',
'| same_history_direction | Common donor direction | Original directions | Preserved |',
'| same_readout_direction | Original directions | Common donor direction | Preserved |',
'| both_same | Common donor direction | Common donor direction | Preserved |', '',
'Primary donor is the already locked focal p, so p’s own scalar effect is identical in all4cells; only the complement changes its directional relation to p. Donor choice was not optimized on direction outcomes. A separately prespecified stable nonfocal donor diagnoses direction-choice dependence.', '',
'**Both-common zero opposition is algebraically forced:** all packet effects share one common cosine with nonnegative norm multipliers. It is a sanity check, not a discovered mechanism or evidence of nonlinear interaction.', '',
'## Main results: existing replication cohorts, primary donor, old context', '',
'| Dataset | Cell | Qualified / defined eligible | Qualifying queries | Same-orientation qualified retention [95% CI] | Sign-opposition retention [95% CI], no magnitude threshold |', '|---|---|---:|---:|---|---|']
for d in ('wikipedia','reddit'):
    s=a['datasets'][d]['replication']['old']['focal']
    for arm in ('actual','same_history_direction','same_readout_direction','both_same'):
        r=s['arms'][arm]
        lines.append(f"| {d} | {arm} | {r['qualified_events']}/{r['defined_eligible_events']} | {r['qualified_queries']}/100 | {pct(r['oriented_retention'])} | {pct(r['sign_opposition_retention'])} |")
lines += ['', 'Qualification retains the previous physical-packet criterion:>=2 packets/stable focal; ep/ec opposite and both>=.01 magnitude; max(|ep|,|ec|)−|ea|>=.01 AND max(|dp|,|dc|)−|da|>=.01. The two gains use separate maxima; the maximizing blocked group need not be the same.', '',
'Retention uses actual-AFFINE positives in each query, then averages positive-containing queries. It does not use the original full nonlinear TGAT positives as denominator and is not a causal contribution share. All-eligible rates, label-only retention, created positives and opposition surviving without qualification are separately saved.', '',
'## Direction selection sensitivity and coverage', '',
'Alternate donor is the largest old-context local deletion-change norm among nonfocal packets present in both contexts; ties use group/row. It is chosen without inspecting the new direction outcomes. Undefined/zero donors remain missing with no outcome-dependent replacement.', '',
'| Set / donor | Physical eligible | Undefined donor readouts / affine positives missed | Positive queries in retention | Same-history oriented retention [95% CI] | Same-readout oriented retention [95% CI] |', '|---|---:|---|---:|---|---|']
for d in ('wikipedia','reddit'):
    for split in ('development','replication'):
        for donor in ('focal','alternate'):
            s=a['datasets'][d][split]['old'][donor]
            h,r=s['arms']['same_history_direction'],s['arms']['same_readout_direction']
            lines.append(f"| {d}/{split}/{donor} | {s['physical_eligible_events']} | {s['undefined_direction_events']} /{s['undefined_affine_positive_events']} | {h['oriented_retention']['context_count']} | {pct(h['oriented_retention'])} | {pct(r['oriented_retention'])} |")
lines += ['', 'The alternate direction preserves the ordering but changes the numerical retention, and some alternate same-history means are below50%. Thus a universal, donor-independent majority claim is not established. Primary gates remain primary; sensitivity is not a rescue and uses its own explicitly reported coverage.', '',
'| Set / donor | Same-history minus same-readout oriented retention, paired query CI |', '|---|---|']
for d in ('wikipedia','reddit'):
    for split in ('development','replication'):
        for donor in ('focal','alternate'):
            r=a['datasets'][d][split]['old'][donor]['same_history_minus_same_readout_oriented_retention']
            lo,hi=r['bootstrap_95_interval']
            lines.append(f"| {d}/{split}/{donor} | {100*r['mean']:+.1f} [{100*lo:+.1f},{100*hi:+.1f}] percentage points |")
lines += ['', 'These paired intervals describe this prespecified comparison; they do not prove that readout directions are the dominant cause of every original nonlinear-model cancellation.', '',
'## Strength and projection-budget diagnostics', '',
'For the original actual-affine positives, normalized cancellation C=(|ep|+|ec|−|ea|)/(|ep|+|ec|). C=0 means no signed cancellation; C=1 is equal opposing effects. Zero budget maps to0. Report C change with paired query intervals; budget medians below pool readouts and are descriptive.', '',
'| Existing replication set | Cell | Query-weighted change in C [95% CI] | Median changed/original scalar projection budget |', '|---|---|---|---:|']
for d in ('wikipedia','reddit'):
    for arm in ('same_history_direction','same_readout_direction','both_same'):
        r=a['datasets'][d]['replication']['old']['focal']['arms'][arm]
        lines.append(f"| {d} | {arm} | {num(r['normalized_cancellation_change'])} | {r['projection_budget_ratio_readout_median']:.3f} |")
lines += ['', 'Individual vector norms are controlled, not scalar projections. The threshold-free sign/C results distinguish actual loss of opposition from a smaller effect that only loses qualification. A budget median near1 does not exclude amplitude changes in individual readouts.', '',
'## Frozen decision gates', '', '| Primary hypothesis across BOTH datasets and BOTH existing cohorts | Result |', '|---|---|']
for key,passed in a['replicated_primary_gates'].items():lines.append(f'| {key} | {"PASS" if passed else "FAIL"} |')
lines += ['', 'Existence requires>=10 qualifying queries per set. Strong persistence requires>=30 actual-positive queries, oriented retention>=50%, lower95%CI>30%. Direction-dependence gates require sign-opposition retention<=50%, upper95%CI<70% in all4sets. Dependence is restricted to this focal-direction intervention, not universal necessity. Both-common sanity has no scientific novelty value.', '',
'## One concrete example per dataset', '',
'For illustration ONLY, choose the first existing-replication query/event in locked query/numeric-event order with actual and same-history qualifying in the same orientation, but no opposite signs under same-readout. Selection is outcome-informed and is not prediction success.', '',
'| Dataset / query / B | Cell | Focal ep | Complement ec | Total indirect ea | Qualified |', '|---|---|---:|---:|---:|---|']
for d in ('wikipedia','reddit'):
    out=json.loads((RESULTS/f'{d}_cancellation_geometry_replication_outcomes.json').read_text())
    example=None
    for case in out['cases']:
        for key in sorted(case['contexts']['old'],key=int):
            row=case['contexts']['old'][key];dr=row['donors']['focal']
            if not dr['defined']:continue
            cells=dr['cells'];actual=cells['actual'];history=cells['same_history_direction'];readout=cells['same_readout_direction']
            if actual['qualified'] and history['qualified'] and actual['ep']*history['ep']>0 and not readout['sign_opposition']:
                example=(case['target_event_id'],key,cells);break
        if example:break
    if example:
        query,b,cells=example
        for arm in ('actual','same_history_direction','same_readout_direction','both_same'):
            r=cells[arm]
            lines.append(f"| {d}/{query}/{b} | {arm} | {r['ep']:+.6f} | {r['ec']:+.6f} | {r['ea']:+.6f} | {r['qualified']} |")
lines += ['', 'The primary focal effect stays fixed; the changes in the complement show how direction heterogeneity can sustain or remove the opposition while individual input/readout lengths stay fixed.', '',
'## Verification and scope', '',
'- All81 regression tests pass: manufactured content-caused versus readout-caused opposition, Householder norm/dot identities, undefined donors, common orthogonal-coordinate invariance, input-only alternate selection and end-to-end native replay.',
'- Every actual-affine event/route reproduces the previous fixed-attention+LMD records within1e-5. First3 panel events/query/context, both donor schemes, all4cells and p/c/all are independently replayed through native module hooks.',
'- Readout-direction interventions are changes to effective path-specific affine coefficients. Native verification uses a mathematically equivalent norm-preserving Householder activation rotation. It does not claim that a single shared decoder parameter edit realizes arbitrary independent path coefficients, or that the transformed history is naturally reachable.',
f"- Independent gradient audit uses the PREVIOUS readout implementation and differentiable hidden inputs, never the new geometry coefficient formula: {proof['packet_coefficients_checked']} packet coefficients on {proof['readouts_checked']} first2-query/context readouts; max coefficient error={proof['maximum_coefficient_error']:.3g}, native historical delta error={proof['maximum_history_delta_error']:.3g}; status **{proof['status']}**.",
f"- Independent full-vector/raw algebra/donor/label/bootstrap/provenance audit status **{audit['status']}**. Every coefficient/change vector is saved in a compressed sidecar with explicit indices and SHA256; smoke vector arrays are exact prefixes of full arrays.",
'- The first auxiliary audit incorrectly required lexicographic JSON traversal to equal numeric vector-append order; corrected to unique, complete vector-index coverage. Original helper and correction note preserved. Coefficient audit I/O was cached after an interrupted slow run. No scientific sources, data, labels, bounds or choices changed.',
'- Main donor has no undefined physical-eligible readouts in the primary old-context sets; alternate exclusions and positive losses are explicitly counted. Entire400-query cohorts remain intact.',
'- Same raw hidden coordinates are used for both factors. Results are invariant under a common orthogonal basis rotation, but not claimed invariant under arbitrary reparameterization with a changed norm metric.',
'- Effects remain conditional on the previously frozen affine mechanism and B-dependent direct-deletion anchor. The experiment does not explain why training learned the weights, establish a raw-history predictor, reverse the failed positive-overlap condition, show temporal specificity or generalize to all TGNNs.', '',
'## Artifacts', '', '- [Protocol](PREREG_TGAT_CANCELLATION_GEOMETRY.md)', '- [Figure PNG](TGAT_CANCELLATION_GEOMETRY.png) /[PDF](TGAT_CANCELLATION_GEOMETRY.pdf)',
'- [Analysis](results/tgat_cancellation_geometry_analysis.json)', '- [Full-vector audit](results/tgat_cancellation_geometry_audit.json)', '- [Independent coefficient audit](results/tgat_cancellation_geometry_coefficient_audit.json)',
'- [Commands](runs/tgat_cancellation_geometry/command.sh)', '- [Tests](runs/tgat_cancellation_geometry/tests.txt)', '- [Global lock](results/tgat_cancellation_geometry_lock.json)',
'- All raw case JSON, compressed vectors, smoke and source archives: `results/{dataset}_cancellation_geometry_*`.', '']
(BASE/'TGAT_CANCELLATION_GEOMETRY_REPORT.md').write_text('\n'.join(lines))
