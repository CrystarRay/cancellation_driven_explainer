# Comparison boundaries

All seven methods use the same target queries, candidate panels, fixed
background history, frozen checkpoint, native preserve-list semantics and
retained-event cardinality. No method receives outcome-guided subset refinement.
The full/diagonal/rank-2/one-gradient quadratic controls enumerate the same
cardinality-constrained subset space. Gradient magnitude and recency are direct
rankings. Random averages 32 uniform draws rather than choosing the best.

The 256 native-output table is the shared exact-estimation cost. The diagonal
and full candidates use precisely the same 16 sampled-context gradients.
The one-context joint-gradient control isolates averaging from joint search
and signed cancellation. The rank-2 candidate is a fixed diagnostic. Timing
is recorded but is not a runtime-matched efficiency benchmark.

The continuous function is the expected native logit under independent random
event retention, not the continuous computational graph of original TGAT.
Derivatives at a binary boundary are native leave-one-event differences.
That ordinary-gradient baseline must therefore be described as the gradient of
the multilinear extension, not vanilla TGAT autograd or an official explainer.

The exact table contains all ultimately evaluated subsets and is used to form
the estimator. Selection receives only matrices/gradients, never actual subset
errors; nevertheless the evaluation is transductive, not an independent blind
test. The 16 extra contexts assess subspace stability using the same table.
They are not an independent corpus of unseen deletion outcomes.

Eight selected panel events are a subset of the full computation history.
The uncompressed background remains present, and root selection favors events
that are directly sampled at prediction time. This is conditional compression.
It does not establish full-history pruning quality or cross-query transfer.

Existing QIEA/CoDy/deletion-only counterfactual results in this repository have
a different objective, candidate pool, retained budget and estimand. They are
not comparators in this table. The adjacent literature cited by the protocol
supplies ideas, not reproduced baselines. No SOTA or verified novelty claim.
