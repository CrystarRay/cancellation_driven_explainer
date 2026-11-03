# Full empirical AGOP for joint event selection

Authorized continuation of the full-matrix proposal. Candidate-only mechanism
diagnostic on the existing four cohorts, not fresh confirmation or a SOTA study.
Anchor: old-camel@a992fd29c32f3b3c040c8c67c771d6f3d9c29e53 and the audited
agop_tgn_completion_v1/REPORT.md. Use the same 20 queries per setting, Wikipedia
and Reddit, TGAT and TGN, existing candidates, checkpoints and native evaluator.
All outputs are isolated here; original sources and results remain unchanged.

## Hypothesis and candidate gate

Researcher idea: full AGOP may select a useful event set by retaining cross-event
gradient alignment that diagonal importance discards. One bounded candidate;
low implementation cost and no new training/gradients, uncertain actual removal
benefit, low patch surface, high estimator/intervention mismatch risk. Worth one
cached diagnostic. No novelty claim or external method transplant is involved.

For each query and each of the same three seeds, reconstruct G = g.T @ g / 16
from cached gradients at Uniform[0.9,1.1] message amplitudes. Use ALL matrix entries
in q(S) = 1_S.T G 1_S = mean_k (sum_{i in S} g_ki)^2. This is the full n by n
empirical event-coordinate matrix; its rank is at most 16. It is not an exact
population AGOP. Off-diagonal entries are gradient alignment, not evidence of
nonlinear interaction. The score approximates squared small simultaneous gate
response. Structural event removal is a distinct intervention.

## Locked selectors (before new native removal evaluation)

Full AGOP maximizes q(S) approximately at each cardinality independently:
four deterministic starts: forward greedy marginal gain, top diagonal, largest
mean signed gradient, smallest mean signed gradient. From each start, at most
20 best-improvement one-event swaps. Accept only gain above
1e-12 * max(1, abs(current objective)). Select the best final objective, ties by
lexicographically ascending event IDs. Greedy ties and swap ties use ascending
event IDs (removed then added for swaps). No objective or optimizer tuning after
results. Including the top-diagonal start guarantees the achieved full objective
is no worse than that start, up to floating-point tolerance. Global optimality
is not claimed; record swap-cap and local-optimum diagnostics.

Single-gradient joint control uses the SAME solver on g_at_one g_at_one.T.
Its largest/smallest signed-gradient starts contain an exact optimum for this
rank-one objective; check against that analytic solution. This separates joint
selection from averaging 16 contextual gradients. Report distinct gradient cost:
one versus 16 per seed. Both new selectors use no native removal feedback.

Retain all nine prior controls with their exact existing ranking/tie rules and
repetition counts: single |g|, |mean g|, mean |g|, AGOP diagonal, rank-2 per-event
score, IG64, attention sum, recency, random32. Diagonal and other additive scores
are solved exactly by top-k; no extra search is necessary. Full-matrix and
diagonal AGOP share exactly the same gradients and candidate/cardinality budget.
This comparison tests a quadratic objective plus its fixed approximate solver,
not a guarantee that any use of full AGOP outperforms a diagonal selector.

## Evaluation and inference

Delete ceil(10%,25%,50%) of each original candidate history, keeping the same
support-limited native preserve-list semantics. No older outside events refill
slots. Primary endpoint is absolute native logit change at 25%; 10% and 50% are
secondary. Average repetitions within query, then weight all 20 queries equally.
This is unsigned model sensitivity, not classification accuracy, probability
points, positive evidence or causal/semantic explanation quality.

Two primary contrasts per setting: full AGOP minus diagonal and minus recency
(eight total). Paired query bootstrap: 10000 resamples, seed20261027, ordinary
95% and family-eight 99.375% percentile intervals. Other method comparisons and
budget results are descriptive. These reused cohorts remain exploratory even
with intervals. Do not pool checkpoints/models or treat context seeds as queries.

Secondary signal diagnostic: at each query/budget, form the unique union of ALL
11 selectors' proposed sets, including all random32 proposals. On the identical
pool, compare the ranking of actual absolute removal with predicted RMS full
AGOP response, sqrt(sum diagonal), sum mean-absolute gradients, and absolute
sum of the original gradient. Use Spearman within pool, average the three context
seeds, then queries. Record undefined correlations instead of silently dropping
them. Pool is method-conditioned and broad random proposals may inflate ranking;
this descriptive diagnostic does not establish optimizer quality or generalization.

## Numerical and provenance boundaries

Reuse only qualified, hash-verified caches. TGN gradients inherit the disclosed
fully masked row derivative correction from completion v2, with native forward
values unchanged and released earlier memory fixed. This is not vanilla-autograd
TGN or attribution through memory formation. The new evaluator and independent
replay use unmodified Host, correction OFF. Prior failures remain preserved.
No new differentiation or numerical-convention change is introduced.

Before native evaluation, save and hash every selection, source cache and code.
Check full objective by the independent gradient-sum formula, marginal/swap
algebra on controlled examples, rank-one exact optimum, cardinality, and equal
candidate identities. Separately load the original model to replay every unique
selected native history (including reused controls), check full-support identity
and model/memory restoration. Keep logs and failures.

Budget: four existing cohorts only, zero training and zero new backward passes;
at most 1040 new native forward evaluations (12 new proposals plus baseline per
query), at most 15000 independent replay calls, 1800 seconds per setting. No
benchmark expansion, hyperparameter search or automatic new cohort.
