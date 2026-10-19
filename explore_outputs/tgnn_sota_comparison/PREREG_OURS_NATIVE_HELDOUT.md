# Prospective target-split correction, before explanation outcomes

2026-10-17. Input audit of the author's unchanged target selector found 7/10
pilot targets in the actual native trainer's training set. The cause is that
training uses 70/15/15 but explanation loading uses 80/10/10, changing which
nodes are excluded from training. Preserve the original target manifest,
audit and diagnostic run; do not silently replace targets in that experiment.

Create a separate ten-target pilot: author's select_test_edges on actual
trainer temporal test_data, with actual train_data and random.seed(42).
Freeze this new list before computing any new explanations. No method score
has been used to select these targets. Require zero actual training overlap
and all ten events in actual temporal test. Use this common target manifest
for future methods. This is an explicit target-eligibility correction to the
native pipeline, not an exact reproduction of its flawed target selection.

Candidate source, computational neighborhoods, mask, greedy search, budget
point20 and native fidelity_plus_logit are unchanged from PREREG_OURS_NATIVE_V1.
First checkpoint execution is provisional. A separate run on the fully trained
early-stopped checkpoint will use these identical targets and candidate source.
