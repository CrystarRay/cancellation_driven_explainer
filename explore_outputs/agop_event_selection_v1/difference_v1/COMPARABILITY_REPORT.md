# Comparison boundaries

Preserve the parent checkpoint, targets, 8-event coordinate panels, retained
background, k=2/4/6, first 16 gate contexts, native intervention and output
metrics. All old selections remain fixed. New candidates compare whole aligned
matrices before and after history restriction, rather than d^T M d in one
unchanged matrix. They therefore test the user's matrix-difference hypothesis.

Full and diagonal greedy searches evaluate the same one-removal neighborhood
size at each step, but can follow different paths. Leave-one-event ranking does
less search. The parent joint-gradient control enumerates all subsets of the
requested size. These are not search- or runtime-matched algorithms; their
actual matrix-estimation counts and times are reported. This experiment asks
whether the proposed matrix-preservation objective has selection utility.

The exact native-output table is shared. Every restricted AGOP is estimated
from the table already available to every comparator. This costs no new native
selection calls but is not free or deployable computation: the parent needed
256 forward evaluations per target, and the estimator uses evaluation vertices.

Outputs on these 20 targets were already inspected. Freezing the new rule before
computing its choices reduces adaptive changes within this comparison; it does
not turn it into a blinded test. Bootstrap intervals are descriptive. No SOTA,
novelty, full-history pruning, causal identification or efficiency claim.
