# Interpretation of the fixed new-query check

The predefined next-stage signal is met on 20 new fixed Wikipedia/TGAT queries.
Diagonal AGOP reaches mean Spearman 0.8276 with native singleton-removal
magnitudes, versus 0.8050 for an original gradient and 0.8229 for mean absolute
gradients. The same 16 gradient observations feed both contextual comparisons.

The paired gain is 0.02259 over the one-gradient reference (bootstrap interval
0.00440–0.04160) and 0.00464 over the matched-cost mean-absolute reference
(0.00221–0.00737). The latter isolates a small incremental ranking gain from
squaring rather than just doing more gradient work. It is not a large effect,
full-matrix contribution, verified novelty claim or general TGNN benchmark win.

Joint-removal curves do not yield uniform superiority. Diagonal AGOP has a
larger mean effect at 10% removal; mean absolute gradients have larger effects
at 25% and 50%. The selected singleton target therefore remains the supported
scope, rather than optimal subset explanation.

All 40 derivative checks and 20 native-identity checks pass; no refinement or
query exclusion was needed. Native replay covers all 1061 evaluated histories
with zero difference. The schema-based inventory excludes 5779 recovered IDs
from 419 saved files; it guarantees no overlap with the original 20 AGOP
development queries, but not absence from every possible historical artifact.

Contextual methods still cost 16 backward passes/query, versus one for the
original gradient. They share that cost in this experiment. No integration or
noise settings were changed, and no additional targets were appended after
results. The appropriate next evidence would be a fixed cross-dataset check
or an aligned official temporal-explainer comparison, not a new within-cohort
variant selected by these results.
