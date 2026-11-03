"""Render a full table and explicit numerical/comparability qualifications."""
import csv
import json
from pathlib import Path

from full_table import HERE, LABELS, PATHS
r=json.loads((HERE/'FULL_TABLE.json').read_text()); rows=r['settings']
titles={'wikipedia_tgat':'Wikipedia / TGAT','reddit_tgat':'Reddit / TGAT',
        'wikipedia_tgn':'Wikipedia / TGN*','reddit_tgn':'Reddit / TGN*'}
parts=['''# Full nine-method TGAT/TGN comparison

All nine methods have now completed on both datasets and both backbones:20 fixed
queries per setting, same queries across the two backbones for each dataset.
The two previously audited TGAT columns are reused; the two TGN columns are new.
The primary metric is mean within-query Spearman between importance scores and
absolute native singleton-event removal logit effects. Higher means better
alignment with individual deletion effects; it is not prediction accuracy.

**TGN* uses a disclosed correction to gradients through fully masked attention
rows, while retaining exactly the released model's native forward predictions.**
Vanilla-autograd TGN runs remain numerically failed. TGN memory is the released
snapshot held fixed and earlier than every query; memory formation is outside
this attribution. No source weights, attention masks, head layout or inference
predictions were repaired or retrained.

## Complete primary table

| Method | Wikipedia / TGAT | Reddit / TGAT | Wikipedia / TGN* | Reddit / TGN* |
|---|---:|---:|---:|---:|
''']
best={k:max(v['methods'],key=lambda m:v['methods'][m]['mean_spearman']) for k,v in rows.items()}
for m,label in LABELS.items():
    cells=[]
    for k in PATHS:
        value=f"{rows[k]['methods'][m]['mean_spearman']:.6f}"
        cells.append('**'+value+'**' if best[k]==m else value)
    parts.append('| '+label+' | '+' | '.join(cells)+' |\n')
parts.append('''
AGOP diagonal has the highest mean on Reddit/TGAT and Reddit/TGN, but its
Reddit/TGN margin over mean absolute gradient is only0.000662 and its interval
includes zero. Mean absolute gradient leads Wikipedia/TGAT; single gradient
leads Wikipedia/TGN. AGOP rank2 is below AGOP diagonal on all four settings.
These results do not establish a general advantage from full-matrix geometry.

Context methods each use16 gradients per estimate from the exact same sampled
gate vectors, repeated with3 fixed seeds; metrics are averaged across seeds.
Single gradient uses1 backward; IG uses64 midpoint samples. Attention sums
mean-head native weights across event occurrences; recent ranks timestamps;
random averages32 rankings, never a best-of selection. They share candidate sets,
ascending event-ID tie breaks and the same native deletion evaluator.

## Paired primary contrasts

AGOP diagonal minus the stated comparator,10000 query bootstrap resamples,
seed20261027. Seeds are not independent query samples. The family interval is
99.375% per contrast for the original eight planned primary comparisons.
Twenty queries and one checkpoint per setting remain exploratory evidence.

| Setting | Comparator | Mean difference | 95% interval | Family interval | Wins/ties/losses |
|---|---|---:|---|---|---|
''')
for k,s in rows.items():
    for m in ('gradient','mean_abs_gradient'):
        d=s['paired_agop_minus'][m]
        interval=lambda a:f'[{a[0]:+.6f}, {a[1]:+.6f}]'
        parts.append(f"| {titles[k]} | {LABELS[m]} | {d['mean']:+.6f} | {interval(d['ci95'])} | {interval(d['ci_family8'])} | {d['wins']}/{d['ties']}/{d['losses']} |\n")
parts.append('''
Wikipedia/TGN is unfavorable for diagonal AGOP: it loses to mean absolute
gradient on19/20 queries. Its mean gap to single gradient is also negative;
the ordinary95% interval excludes zero, while the conservative family interval
just crosses zero. Reddit/TGN improves over the one-gradient control but does
not establish an improvement over the equal-compute mean-absolute control.

## TGN numerical correction and verification

The native implementation adds a constant finite mask of approximately-1e10 to
attention dot products. Float32 spacing there is1024, so small changes in q/k
can disappear from the actual forward result, while ordinary autograd continues
to propagate a nonzero sensitivity. Fully masked rows may also round into
nonzero bins with tied attention maxima. This is an implementation/numerics
issue, not evidence that all TGN architectures are unsuitable for AGOP.

The final correction freezes the q/k derivative of a constant, entirely masked
float32 attention row, retaining its native values and value-path gradients.
It applies only during gradient calculation. The scoped wrapper restores
`torch.baddbmm` afterward. This is a documented local finite-precision sensitivity
convention, not the unchanged real-arithmetic derivative. Mask-bin crossings
are discontinuities, so finite-difference qualification remains necessary.
Native head/mask batching semantics are retained, including their limitations.

The first correction handled only rows whose masked output equaled the original
mask exactly. It passed220/220 Reddit checks but134/220 Wikipedia checks.
The saved bin diagnosis showed what it missed. The final version handles all
fully masked constant rows and was applied to BOTH datasets, without choosing
a variant by importance results. All first-attempt and original failure records
remain. No target, score definition, context seed, tolerance or metric changed.

Each final TGN cohort passed220/220 derivative directions across20/20 queries:
ones and first context for each seed, each with a maximum coordinate and a
random direction, plus three IG-path points. Same fixed tolerance and previously
disclosed finite-difference step ladder. Exact independent trace occurrence
counts, all-one/native identity, full-support identity and memory restoration
also pass. These are bounded numerical checks, not proof of every derivative.

Every gradient point also had a separate unmodified native forward comparison:
4800 checks across qualification and scoring, all scalar prediction differences
exactly zero. All48 context points and all64 IG points per scored query are
covered, plus the all-one point. Five focused numerical/unit tests pass.

Unmodified Host, with correction OFF, evaluates every deletion and independently
replays all results using a separately loaded model:3386 Wikipedia/TGN histories
and5830 Reddit/TGN histories,9216 new native replays, maximum logit error0.
Including the previous TGAT audits,18366 histories across the four displayed
columns replay exactly. Rank/cardinality, cached effect arithmetic and scoring
formulas are checked; SciPy independently reproduces every correlation.

## Joint event selection

For each query, remove the top ceil(10%,25%,50%) ranked original candidate events
using native preserve-list semantics. The original candidate support is fixed:
older events outside that support do not refill sampler slots. These are average
absolute logit changes, not accuracy or probability percentage points.
Bigger means a larger prediction perturbation under this defined evaluator.

Recent-event selection gives the largest mean change at all12 setting/budget
points. Strong individual-event ranking therefore has not translated into a
better joint-deletion selector for AGOP. This is an observed secondary result,
not a claim that recency is the best semantic explanation of these models.
''')
curve_rows=[]
for k,s in rows.items():
    parts.append(f"\n### {titles[k]}\n\n| Method | Delete10% | Delete25% | Delete50% |\n|---|---:|---:|---:|\n")
    for m,label in LABELS.items():
        vals=[s['methods'][m]['mean_absolute_removal_change'][f] for f in ('0.1','0.25','0.5')]
        parts.append('| '+label+' | '+' | '.join(f'{v:.6f}' for v in vals)+' |\n')
        for f,v in zip((.1,.25,.5),vals): curve_rows.append([k,label,f,v])
parts.append('''
## Cancellation diagnostic from the cached gradients

No extra model evaluation, score changes or event selection were used here.
With the same16 gradients, switching |mean g| to mean|g| removes sign cancellation.
The paired average ranking gain is positive in all four cohorts. This isolates
aggregation order within the contextual methods; it does not show that all
benefit relative to the one-point gradient is cancellation-driven.

Sign-flip fraction is the fraction of event coordinates with both positive and
negative gradients among the16 contexts, averaged across seeds and queries.
Magnitude-weighted cancellation is sum(mean|g|-|mean g|)/sum(mean|g|), likewise
averaged. The diagnostics are descriptive; the bootstrap intervals below are
nominal and are not part of the prespecified primary eight-comparison family.

| Setting | Events with sign flips | Magnitude-weighted cancellation | Mean-absolute minus absolute-mean ranking | Nominal95% interval |
|---|---:|---:|---:|---|
''')
for k,s in rows.items():
    z=s['cancellation']; d=z['paired_mean_abs_minus_abs_mean']
    parts.append(f"| {titles[k]} | {z['mean_sign_flip_event_fraction']:.2%} | {z['mean_magnitude_weighted_fraction']:.2%} | {d['mean']:+.6f} | [{d['ci95'][0]:+.6f}, {d['ci95'][1]:+.6f}] |\n")
parts.append('''
Mean absolute gradient still underperforms the original single-point gradient on
Wikipedia/TGN. Avoiding cancellation helps compared with signed averaging, but
averaging across message contexts is not uniformly beneficial. AGOP additionally
weights variation in gradient magnitude; that extra weighting is not consistently
helpful either. These two effects must not be conflated.

## Cost and limitations

Per query, shared score extraction uses113 backwards:1 original point,48 across
three16-context estimates,64 IG points. The native-forward identity audit adds113
extra forward calls per TGN query, and is explicitly counted in the raw records.
Each contextual method alone uses16 backwards/seed; no equal-runtime advantage
over one gradient is claimed. Timing was not a dedicated performance benchmark.

IG64 is a fixed quadrature approximation along zero-to-one message amplitudes,
not a converged official explainer reproduction. Mask-bin discontinuities can
leave integration residuals even when sampled local derivatives pass checks.
Its completeness residuals are therefore reported, rather than hidden:

| Setting | Mean absolute IG residual | Maximum absolute IG residual |
|---|---:|---:|
''')
for k,s in rows.items():
    parts.append(f"| {titles[k]} | {s['mean_abs_ig_completeness_error']:.6f} | {s['max_ig_completeness_error']:.6f} |\n")
parts.append('''
In particular Wikipedia/TGN has a substantial IG residual; this table must not
be described as defeating a fully converged/optimized IG method. Local salience
scores and discrete structural deletion have different perturbation semantics;
the table measures their empirical alignment. Scores are unsigned, and do not
identify causal or supporting-versus-opposing evidence.

The nine listed methods are the current implemented controls and AGOP variants.
Official TempME/TGNNSHAP training/connector limitations from the prior audit remain;
this is not a complete SOTA benchmark. No new training, source-weight changes,
query filtering, best-seed selection or result-driven score tuning was performed.

## Artifacts

- [full_table.csv](full_table.csv), [joint_deletion.csv](joint_deletion.csv), [FULL_TABLE.json](FULL_TABLE.json).
- [Final runs](runs_v2/), [initial correction runs](runs/), [original validation](../agop_validation_v1/REPORT.md).
- [Initial protocol](PROTOCOL.md), [final numerical amendment](PROTOCOL_V2.md), [bin diagnosis](MASK_BIN_DIAGNOSIS.json).
- [Correction implementation](correction_v2.py), [arithmetic/analysis](full_table.py), [test log](unit_tests_v2.log).
- [Comparability](COMPARABILITY_REPORT.md), [scientific change log](SCIENTIFIC_CHANGELOG.md).
''')
(HERE/'REPORT.md').write_text(''.join(parts))
with (HERE/'joint_deletion.csv').open('w',newline='') as f:
    writer=csv.writer(f); writer.writerow(['setting','method','fraction','mean_absolute_logit_change']); writer.writerows(curve_rows)
