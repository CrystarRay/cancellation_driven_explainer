# Comparability boundaries

This uses the existing native TGN checkpoint, strict zero-memory replay and
retained-only neighbors, but restricts the candidate pool to eight events and
uses six reused targets. Results must not be pooled with the previous 60-case
study or compared as a published MemExplainer reproduction. Checkpoint training
was truncated to 100 batches/epoch and unstable after its early best epoch.

The continuous gate is the exact Bernoulli/multilinear extension of discrete
replay outputs. Its derivatives are finite native event contrasts, not the
Jacobian of a fractional-message implementation. A positive result would
support this specific gate/objective/search combination only.

AGOP methods share 37 near-full-history calibration masks. LRP reuses existing
attribution (its tracing cost is not remeasured); recency requires none.
All adaptive methods get eight correction probes. Random search45 matches
the number 37+8 of native subset evaluations for gradient methods, but has
no Jacobian fitting cost. Exhaustive audit/oracles are retrospective ceilings.

Source-backed rationale: repository agop_geometry_explainer_v1/REPORT.md exposes
partner-role transfer and singleton-additivity errors. Multilinear extension
is an explicit mathematical construction, not claimed novel. Gradient outer
product analysis follows the prior AGOP definition; see
https://arxiv.org/abs/2212.13881 . Native attribution reference:
https://arxiv.org/abs/2607.07716 . No comprehensive novelty search is claimed.
