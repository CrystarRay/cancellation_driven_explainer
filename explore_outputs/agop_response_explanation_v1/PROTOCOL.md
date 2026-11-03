# Query-specific AGOP response explanation

The researcher explicitly moved away from counterfactual explanation and event
selection. This prototype describes a prediction's response geometry: event
availability directions, their signed mean responses, and context variability.
There is no subset, prediction-flip or deletion-fidelity optimization.

Use the existing 20 Wikipedia/TGAT query profiles, same eight event-retention
probability coordinates, fixed background history and exact multilinear
expected-logit function. Reuse the first 16 gradients for the explanation and
the remaining 16 for descriptive subspace assessment. These gradients were
already inspected in prior diagnostics. No new native outputs, targets,
training, gradients or context draws. Freeze code and input hashes before run.

For each query let mu=mean(g), C=mean((g-mu)(g-mu)^T). Report the exact identity
M=mu mu^T+C. The first term is a stable signed response direction; C measures
variation of the response across randomized histories. C is not a Hessian,
causal graph, or direct event-interaction estimator. Decompose C into variation
along the mean direction and remaining directions; amplitude variation alone
need not create a new explanatory direction.

The explanation contains the full AGOP eigenspectrum and leading direction,
the covariance leading direction, each event's mean derivative, derivative
standard deviation and sign frequency, and event ID/endpoints/time metadata.
Orient eigenvectors so their dot product with mu is nonnegative. If mu is
orthogonal/zero, orient the largest-magnitude coordinate positively; this is
a display convention, not output support attribution. Use mu itself to state
whether increasing an event's retention probability tends to raise or lower
the expected logit. A mean response can be tiny; do not invent semantic labels.

For all 20 queries report AGOP top-1/top-2 held-out gradient energy and mean-
gradient-direction energy at dimension 1. Use paired query-bootstrap intervals
(5000 resamples, seed 20261027) to assess whether the leading AGOP direction
adds descriptive subspace coverage beyond the mean gradient. Projection uses
actual held-out gradients; this measures sensitivity coverage, not independent
prediction of gradients or logits. A zero mean defines no baseline direction
and has coverage 0, with its count disclosed. Require positive gradient energy
for these nonconstant cached queries.

Choose the first existing plan query for the illustrated explanation before
computing profile summaries; no result-based example selection. Create a
standalone PNG/PDF and a Markdown card. Do not compare raw eigenvectors across
queries, since their event coordinates represent different identities.

Mathematical checks: exact moment decomposition, constant linear sensitivities,
opposing gradients with zero mean, and sign inversion (same M, reversed mu).
Validate all original full matrices and asset/source hashes. No new claim of
novelty: active-subspace gradient second moments and AGOP attribution already
exist. Bounded primary-source contrast:

- https://arxiv.org/abs/1408.0545 : active subspaces from average products of
  derivatives; estimation and subspace uncertainty.
- https://arxiv.org/abs/1510.04361 : activity scores from active subspaces.
- https://arxiv.org/abs/2605.12816 : AGOP-based image attribution, including a
  training-distribution diagonal prior. This prototype is instead a query-local
  event-availability response description; it does not reproduce that method.

This is a candidate explanation format and a descriptive cached prototype.
Subspace stability is not semantic explanatory correctness, and neither low
rank nor a heatmap establishes a research contribution. Inputs are retention
probabilities, not native event attributes or the unsmoothed TGAT graph.
Future semantic or feature-space explanation would require a separately defined
target and validation. Stop after profiles and scope assessment, without
automatically expanding the benchmark or restarting deletion-based evaluation.
