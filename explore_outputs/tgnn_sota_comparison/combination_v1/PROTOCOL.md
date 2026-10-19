# Mechanism-guided combination search, candidate v1

2026-10-18. Explicit authorization: "先用第一条吧" (use mechanism-guided
combination search first). Branch: exp/qiea-mechanism-combination-v1. Anchor:
qiea_native/ours.py and runs/qiea_native_deletion_pilot10_v2, backed by source,
checkpoint, plan and saved-explanation hashes in lock.json. No native source,
anchor scorer, checkpoint, metric, or previous experimental artifact is edited.

## Single bounded change

Keep the current calibrated first-layer-superposition / native-top-layer
surrogate. Change selection only: cardinality-layered beam width4, single and
double event additions, and one exhaustive single-event-swap pass at each
cardinality. All candidates remain eligible. Rank proposals by directional
predicted logit decrease, not by opposite sign alone or an unvalidated overlap
filter. At most 50,000 unique surrogate set scores per target, including the
old greedy path. Enumerate deterministically by event index if the cap is hit;
record truncation. The final choice is the best evaluated set at or below the
native deletion cap, including the empty set and the old greedy prefixes.
Thus the predicted objective cannot decrease relative to the old greedy path;
there is NO such guarantee for real-model fidelity.

Variants: (1) unchanged mechanism + old greedy selection, (2) the same
combination search with additive singleton-logit scoring, (3) mechanism + new
combination search. The latter two have identical search rules, beam width,
score ceiling and native singleton information; actual adaptive proposals and
score counts can differ. Native singletons and lower-layer batches are cached
once per target and their full costs are disclosed. No extra joint native
queries during search, no true-forward correction, no QIEA-guided mutations.

## Data and checks

Development: the already-inspected ten native CF-existing Wikipedia/TGAT
targets. Validation: original CF-existing CSV rows10..19 (zero-based), chosen
before new explanation outcomes; retain their ORIGINAL CSV row index for QIEA
hop-cache lookup. Assert no overlap with development. This is disjoint
validation of this candidate, not a claim of a pristine global benchmark or
temporal training/test separation. Do not replace a failed target.

Both cohorts keep the released native TGAT, two layers, K10, existing-positive
predictions, sparse_ratio0.1 and native preserve-list deletion semantics.
Metric: 100*(p_full-p_deleted), percentage points, larger is better.
Original QIEA500/default func_index1 and GreeDy serve as native baselines on
validation; reuse their completed development records. Native round-vs-floor
budget differences, if any, must be reported, not silently repaired or dropped.
TGNNSHAP connector work and further datasets are outside this candidate change.

Before runs: test pair-lookahead escape, swap escape, additive optimum,
budget/uniqueness and deterministic scoring limits on synthetic scoring
functions. Each real target must pass empty/singleton identity1e-5. Save all
three selected sets and predicted scores BEFORE jointly scoring any of them.
Repeat-load the model for independent final-set replay; verify source hashes.

## Evidence and stop rules

Report development and validation separately. Primary candidate comparisons:
mechanism+combination vs unchanged mechanism+greedy (search effect), and vs
additive+combination (mechanism effect). Use paired mean differences, per-target
wins/ties/losses, and query-bootstrap95% intervals (10,000 draws, seed20261018).
Treat n10 as preliminary evidence, not SOTA or statistical power assurance.
Preserve cases where wider search worsens true fidelity despite a better
surrogate score: these reveal surrogate exploitation rather than a search bug.
No post-outcome parameter selection or target changes. Run at most these two
ten-target cohorts, two single-CPU jobs,20min/job; no training or full benchmark.

Source grounding: the mechanism and current surrogate are local evidence.
General interaction explainers already exist (e.g. MAGE,
https://arxiv.org/abs/2405.14352); this is not a novelty claim for pair search.
