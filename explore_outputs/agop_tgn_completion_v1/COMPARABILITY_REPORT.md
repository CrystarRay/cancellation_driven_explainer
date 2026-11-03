# Comparability boundary

The full table reuses audited Wikipedia/Reddit TGAT results and newly completes
Wikipedia/Reddit TGN on the same20 queries/dataset and9 fixed scoring methods.
Within each setting all methods share original sampled candidates, native
preserve-list structural deletion, actual event counts, event-ID tie breaking,
context seeds and metric aggregation. No cross-model averaging is the headline.

TGN columns use unchanged native forward predictions with a documented change to
masked-row gradients. This is a finite-precision derivative convention, not
vanilla native autograd. All gradient points are checked against unmodified
native forward values, and every evaluation/replay runs without any correction.
Original-autograd TGN failures remain failures; successful corrected columns must
not be substituted for them without the footnote. The native head/batch masking
implementation is preserved, not claimed to be repaired to a clean paper model.

TGN conditions on frozen released memory preceding query time; it does not
attribute memory formation. Checkpoints/data/targets are inherited unchanged.
First numerical correction failed Wikipedia; final correction handles rounding
bins and was applied to both datasets before inspecting its performance, not
chosen per dataset by importance metrics. No changed tolerance or target removal.

AGOP diagonal, rank2, mean and mean-absolute use identical16 gradients per seed.
Three seeds quantify estimator randomness on one checkpoint, not three model
replications. Original gradient1, IG64, attention, recency and random32 have
different costs. Correction forward-audit overhead is recorded separately.

Primary equal-query mean Spearman measures unsigned single-deletion alignment.
Secondary group deletion curves do not measure semantic explanation correctness.
Recent events lead every one of the12 displayed average group-deletion points.
AGOP has no demonstrated general joint-selection advantage. Its full-matrix
geometry has no consistent advantage over the diagonal or simpler gradients.

IG64 approximation has a substantial Wikipedia/TGN completeness residual; native
mask-bin discontinuities limit an integral of local gradients. Disclose this
alongside the result, with no claim against an optimized/converged official IG.
Official TempME/TGNNSHAP compatible assets/connectors remain unavailable; the nine
implemented score rules are not the entire temporal-explanation literature.

Paired primary intervals use10000 query bootstrap draws and the original family8
correction. Cached cancellation diagnostics are secondary, with nominal intervals;
do not count them as extra confirmed hypotheses. No global SOTA or novelty claim.
