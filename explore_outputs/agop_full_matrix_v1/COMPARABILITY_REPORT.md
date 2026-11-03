# Comparison boundaries

Current research is old-camel@a992fd29c32f3b3c040c8c67c771d6f3d9c29e53 and
the four qualified caches named in plan.json. There are 20 queries per setting;
backbones share query IDs within each dataset. The two datasets and checkpoints
are not pooled into an overall performance score.

Full AGOP and diagonal/mean-absolute controls share the exact same cached
16-context gradients, repeated with the same three seeds. Full AGOP uses all
entries of that empirical matrix, whose rank is at most 16, with a fixed bounded
approximate quadratic optimizer. Diagonal and the other additive objectives
use exact top-k. Cardinalities, candidates, deletion forward evaluation and
seeds are matched; computational complexity of the selectors is not identical.
No globally optimal full-matrix subset or equal-runtime superiority is claimed.

Single-gradient joint uses one gradient, the same search implementation, and
contains the analytic rank-one optimum among its starts. It is a necessary
control for joint signed-response selection, not an equal-gradient-cost control.
Recency uses timestamps. Random averages all 32 fixed proposals, never best-of.
All nine pre-existing baseline selections are regenerated and their native
values reused only through verified caches and then independently replayed.

Primary metric here is absolute native logit change after deleting 25% of the
candidate events. The prior table's roughly 0.83 values were singleton-rank
Spearman correlations; these are different endpoints with different units.
Changes at 10% and 50% are secondary. Large unsigned changes can increase or
decrease the prediction; they do not establish supportive evidence, semantic
quality, downstream task accuracy, or intervention realism.

The preserve list excludes events outside the original receptive-field support.
Deleting an event changes neighborhood structure/attention, unlike the small
continuous message-amplitude changes that AGOP gradients describe. The pooled
set-score Spearman diagnostic is explicitly method-conditioned and descriptive.
It is not a fresh sample or a causal interaction test. Cross-event AGOP entries
encode gradient alignment; a linear additive predictor can have a dense AGOP.

TGN uses the previously qualified masked-row derivative convention in its
cached gradients, with native forward predictions unchanged and released
earlier memory held fixed. Vanilla-autograd TGN failed earlier numerical
qualification. New evaluation and replay use unmodified native forwards with
the correction absent. The study does not attribute effects through memory
formation or claim clean official TGN reproduction. The prior IG64 numerical
limitations and absent compatible TempME/TGNNSHAP connectors remain unchanged.

No new SOTA baselines, external literature/novelty claim, parameter tuning,
checkpoint selection or fresh-cohort confirmation is included in this scope.
