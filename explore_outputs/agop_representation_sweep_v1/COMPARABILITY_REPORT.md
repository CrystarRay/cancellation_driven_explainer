# Comparison boundaries

All 12 output definitions use the same event gates, candidates, full-history
reference, native checkpoint, 37 calibration histories and eight optional
correction probes. Raw output magnitudes differ; compare downstream errors
and ranks, not AGOP traces across representations. Endpoint-memory metrics
omit other nodes' memory and graph paths; they are deliberately partial views.

Validation cases are new to the gate experiment but previously used for other
research. They share three historical cutoffs, so they are not 18 independent
datasets. One unstable/truncated-training checkpoint, one dataset, eight-event
pool, no negatives/accuracy/general transfer assessment. Exact all-mask replay
is an audit, not scalable inference. Existing LRP cost is not remeasured.
This is a candidate-only exploratory study, not a benchmark reproduction.

The previous six cases are dev only. A winner from a 12-way validation table is
posthoc; only the dev winner is selected before validation. No model selection
is allowed on the 18-case table. Candidate selection and matrix scores are
sealed before outcomes within each split. Random-search expectations average
all possible draws of the stated size, removing the previous single-seed issue.

No live neural-memory Jacobian is measured: derivatives refer to independent
whole-event Bernoulli retention and exact paired replay differences.
