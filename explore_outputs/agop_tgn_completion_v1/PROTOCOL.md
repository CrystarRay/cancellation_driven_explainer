# Complete the nine-method TGN table with a disclosed numerical correction

User explicitly requested TGN runs for all currently discussed methods and a full
table. Scope: the nine methods from agop_validation_v1, both datasets, same20
locked query IDs/dataset, same frozen checkpoints, histories, seeds, costs and
native deletion evaluator. Reuse audited TGAT outcomes. No training, new query
selection, official-explainer expansion or hyperparameter search.

## Engineering correction and scientific boundary

The previous original and resolution-extension TGN runs remain failed and
immutable. A finite -1e10 attention mask can entirely erase a dot-product term
in float32, producing the same constant mask in the forward result while vanilla
autograd propagates nonzero q/k gradients through uniform attention weights.
Excluded smoke query605202 confirms corrected derivative .19645 versus finite
difference .19670 and unchanged native prediction6.515614. A difficult existing
qualification-only query136177 likewise gives2.65803 versus2.65753. These are
numerical debugging evidence, not importance/removal outcomes or new test queries.

Correction: during gradient evaluation only, wrap Python torch.baddbmm. For rows
with a constant finite mask below -1e9, every element masked, and output exactly
equal to the mask, replace that row by its detached identical value. This stops
q/k derivative paths through the erased addition; value gradients remain. Other
rows keep ordinary autograd. Restore original torch.baddbmm at context exit.
No mask relocation, head reordering, weights, inference or memory changes.
No vendor source edits. This is an explicit finite-precision sensitivity
convention/engineering correction, not unchanged vanilla autograd or a new AGOP
method. TGN columns must be marked accordingly; known native batching/mask and
fixed-memory semantics remain. Do not claim a clean official TGN reproduction.

For EVERY corrected gradient evaluation, separately calculate its unmodified
native gated prediction and require BITWISE equal scalar output (error0), including
all48 context samples and all64 IG quadrature samples. Record counts and mask
coverage, finite gradients, restored state and numerical checks.

## Qualification before method outcomes

Each of20 queries: native/all-one and full-support identities <=1e-6, exact trace
occurrence counts, earlier fixed memory and state restoration. Seven gate points:
ones; first context of each of3 original seeds; IG path alpha1/128,.5,127/128.
At ones and each context check largest-gradient coordinate AND seeded random unit
direction (8 checks), plus largest coordinate at3 IG points (3):11 checks/query.
The original explicit tolerance remains .005+.05*abs(derivative). Epsilon .001;
on failure BOTH .0001 and .00003 must pass; otherwise BOTH .00002 and .00001 must
pass, as already disclosed in the previous numerical-resolution study. No further
step/tolerance adaptation. Preserve failures and all queries. If any fail, do not
label the setting qualified: still finish the requested nine-method descriptive
table in a clearly separate unqualified run, with its invalid-gradient warning
on every affected column. Such values are not valid performance evidence.

## Fixed methods and evaluation

One-gradient, |mean g|, mean|g|, mean g² (primary AGOP diagonal), rank2 activity,
IG64, mean-head/summed-occurrence attention, recent timestamps, random32 average.
Contexts Uniform[.9,1.1],16 each, seeds20261027/20261037/20261047 plus query ID;
seed metrics averaged, not best seed. Identical score definitions from previous
locked campaign, including ordinary-method unsigned rankings and event-ID ties.
Each contextual method alone uses16 backwards/seed; IG64 uses64. Correction audit
adds native forward calls, reported separately; do not claim equal runtime to
one gradient. Three seed repeats are not three checkpoints or independent queries.

Save all scores before native removal outcomes. Reuse the original evaluator
and replay implementation with UNMODIFIED Host; correction inactive. Single
native candidate-event removal absolute logit effect versus score Spearman is
primary, equal query weighting. Secondary highest-ranked10/25/50% deletions;
original preserve-list support restriction, no external older-neighbor refill.
No prediction-flip objective. Audit every distinct native history by reloading
unmodified model; verify selections/cardinality and SciPy correlation/arithmetic.

Paired AGOP-minus-gradient and AGOP-minus-mean-absolute contrasts:10000 query
bootstraps, seed20261027,95% and original family8 conservative99.375% intervals.
Report all9 methods, seed variation, unchanged-forward checks, qualification
status, actual costs and IG completeness residuals. Results remain exploratory
with one checkpoint and20 queries/dataset. A cancellation diagnostic may be
computed from already cached gradients without tuning scores or selection.

## Bounds and records

Source/data/checkpoint hashes inherited from prior locked plans; additionally lock
this protocol, correction/tests/runner and installed torch.nn.functional source.
New isolated directory; keep prior failures intact. Each setting <=30 minutes
scoring, <=10000 native evaluation calls and30 minutes evaluation; independent
replay calls separate. Stop after both existing TGN cohorts and the full table.
