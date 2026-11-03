# Full nine-method TGAT/TGN comparison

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
| Single gradient | 0.819475 | 0.705150 | **0.786577** | 0.571616 |
| Absolute mean gradient | 0.807209 | 0.706423 | 0.741811 | 0.577933 |
| Mean absolute gradient | **0.835878** | 0.742413 | 0.756510 | 0.591054 |
| AGOP diagonal | 0.833169 | **0.748682** | 0.748914 | **0.591716** |
| AGOP rank-2 | 0.827304 | 0.728167 | 0.736535 | 0.583289 |
| Integrated Gradients (64) | 0.747613 | 0.554924 | 0.689135 | 0.587643 |
| Attention sum | 0.621084 | 0.403284 | 0.282400 | 0.387629 |
| Recent events | 0.503286 | 0.183614 | 0.535415 | 0.226983 |
| Random (32 average) | -0.000131 | -0.001393 | 0.004725 | 0.002518 |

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
| Wikipedia / TGAT | Single gradient | +0.013694 | [-0.002275, +0.030197] | [-0.008763, +0.036543] | 13/0/7 |
| Wikipedia / TGAT | Mean absolute gradient | -0.002709 | [-0.007002, +0.000747] | [-0.008974, +0.001762] | 10/0/10 |
| Reddit / TGAT | Single gradient | +0.043533 | [+0.031623, +0.054715] | [+0.026788, +0.058493] | 18/0/2 |
| Reddit / TGAT | Mean absolute gradient | +0.006269 | [+0.003819, +0.008679] | [+0.002867, +0.009566] | 19/0/1 |
| Wikipedia / TGN* | Single gradient | -0.037663 | [-0.069583, -0.009959] | [-0.082882, +0.000106] | 6/0/14 |
| Wikipedia / TGN* | Mean absolute gradient | -0.007596 | [-0.013459, -0.003248] | [-0.016316, -0.002108] | 1/0/19 |
| Reddit / TGN* | Single gradient | +0.020100 | [+0.009703, +0.031282] | [+0.005582, +0.035441] | 16/0/4 |
| Reddit / TGN* | Mean absolute gradient | +0.000662 | [-0.001088, +0.002472] | [-0.001637, +0.003193] | 10/0/10 |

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

### Wikipedia / TGAT

| Method | Delete10% | Delete25% | Delete50% |
|---|---:|---:|---:|
| Single gradient | 1.833233 | 2.910979 | 3.262047 |
| Absolute mean gradient | 1.612382 | 2.513733 | 3.461271 |
| Mean absolute gradient | 1.999426 | 2.767082 | 3.584682 |
| AGOP diagonal | 2.044420 | 2.742286 | 3.435992 |
| AGOP rank-2 | 1.957261 | 2.624207 | 3.729586 |
| Integrated Gradients (64) | 2.258618 | 2.752746 | 4.461145 |
| Attention sum | 1.675493 | 2.284091 | 3.325700 |
| Recent events | 3.038879 | 4.502261 | 5.291546 |
| Random (32 average) | 0.511993 | 0.900940 | 1.601533 |

### Reddit / TGAT

| Method | Delete10% | Delete25% | Delete50% |
|---|---:|---:|---:|
| Single gradient | 2.106969 | 4.374743 | 6.569536 |
| Absolute mean gradient | 2.540604 | 5.246976 | 7.076455 |
| Mean absolute gradient | 2.665581 | 5.588644 | 7.503979 |
| AGOP diagonal | 2.861953 | 5.630041 | 7.495161 |
| AGOP rank-2 | 2.724897 | 5.693560 | 7.571705 |
| Integrated Gradients (64) | 4.971816 | 6.648149 | 7.107334 |
| Attention sum | 2.720984 | 4.752937 | 6.861529 |
| Recent events | 7.275432 | 8.369692 | 8.963259 |
| Random (32 average) | 0.358610 | 0.789274 | 1.860589 |

### Wikipedia / TGN*

| Method | Delete10% | Delete25% | Delete50% |
|---|---:|---:|---:|
| Single gradient | 1.099514 | 1.465862 | 2.290320 |
| Absolute mean gradient | 1.044763 | 1.517814 | 2.406101 |
| Mean absolute gradient | 1.128505 | 1.659287 | 2.267649 |
| AGOP diagonal | 1.065236 | 1.624500 | 2.295329 |
| AGOP rank-2 | 1.075918 | 1.557088 | 2.331495 |
| Integrated Gradients (64) | 1.334071 | 1.487574 | 2.608403 |
| Attention sum | 0.593527 | 1.252837 | 1.219526 |
| Recent events | 1.828617 | 3.043727 | 3.320676 |
| Random (32 average) | 0.308427 | 0.540953 | 0.879067 |

### Reddit / TGN*

| Method | Delete10% | Delete25% | Delete50% |
|---|---:|---:|---:|
| Single gradient | 5.390363 | 5.821131 | 5.972866 |
| Absolute mean gradient | 5.235807 | 5.762776 | 5.895655 |
| Mean absolute gradient | 5.015170 | 5.347189 | 5.634679 |
| AGOP diagonal | 4.947444 | 5.657330 | 5.705416 |
| AGOP rank-2 | 5.037573 | 5.575406 | 5.775340 |
| Integrated Gradients (64) | 4.131632 | 5.542429 | 5.615246 |
| Attention sum | 0.806610 | 3.442675 | 5.595624 |
| Recent events | 6.849128 | 7.386461 | 7.158122 |
| Random (32 average) | 0.436979 | 0.964901 | 1.917604 |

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
| Wikipedia / TGAT | 29.08% | 3.98% | +0.028669 | [+0.017293, +0.041060] |
| Reddit / TGAT | 28.23% | 2.47% | +0.035991 | [+0.027837, +0.044583] |
| Wikipedia / TGN* | 35.20% | 15.67% | +0.014699 | [+0.005357, +0.025480] |
| Reddit / TGN* | 24.28% | 2.91% | +0.013121 | [+0.005985, +0.020680] |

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
| Wikipedia / TGAT | 0.017452 | 0.122282 |
| Reddit / TGAT | 0.029312 | 0.113300 |
| Wikipedia / TGN* | 0.325380 | 0.766789 |
| Reddit / TGN* | 0.004105 | 0.023409 |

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
