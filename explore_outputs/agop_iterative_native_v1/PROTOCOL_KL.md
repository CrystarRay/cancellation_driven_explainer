# Native KL selection and evaluation, fixed before rerun

Run on main. This supersedes MPE as the primary metric without overwriting the prior run.
Use the same 20 consecutive targets, checkpoint, native full candidate pools and keep3
budget as runs/native20. Native preparation and prior actual replay caches are read-only,
with hashes frozen before rerun. All model/source inputs of the previous run remain locked.

Primary evaluation and replay acceptance: original MemExplainer kl_divergence applied to
binary_prob_vector(original probability) and binary_prob_vector(selected probability),
including the source clipping and normalization. Lower is better. Absolute probability
error is secondary. AGOP remains logit wrt pre-encoder features; its proposal score remains
the original averaged squared affine-logit residual. Up to four rounds with eight probes
per round. Frozen-gradient control keeps initial gradients but updates local replay mapping.

MemExplainer uses original signed native attribution and the same exact cardinality KL
optimizer substitution as the previous run (MOSEK unavailable; exhaustive enumeration).
Every distinct retained winner is independently evaluated by the literal native replay body.
Previously replayed features/logits may be reused by exact history identity. Gradient contexts
are actually replayed to retain raw pre-encoder tensors, with cache parity checked. New histories
are replayed normally. Logical budgets charge all requested unique histories including cached
ones; warm-cache wall time is not evidence of computational efficiency.

Random8 chooses by native KL, not probability error. After AGOP selections are sealed, reuse
the existing uniform panels, computing the expected minimum KL of eight distinct samples.
Include random controls matched to logical selection and total replay budgets. Conditional
panel estimates retain Monte Carlo uncertainty. Report paired source-cluster bootstrap intervals
(10,000 draws, seed 2026110804), frozen control and matched-budget controls regardless of outcome.
This is a 20-target training-prefix pilot, not a paper-level reproduction or held-out accuracy test.
