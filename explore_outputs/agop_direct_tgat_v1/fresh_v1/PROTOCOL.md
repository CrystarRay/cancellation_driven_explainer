# Fresh-query, matched-compute check of diagonal AGOP

Researcher asks what to try next after the direct TGAT pilot. Conduct one bounded
follow-up: test the development-selected averaged squared-gradient event score
on 20 fixed new queries, with matched-compute gradient controls. No training,
architecture changes, rank search, noise search or temporal-explainer expansion.

## Target and implementation lock

Reuse Wikipedia/TGAT, the same verified assets and same direct message-gate
adapter, all original sampled historical events per query, frozen recent-10
sampling, and native preserve-list deletion semantics.

Before scoring, inventory existing plan/selection/target/manifest JSON files
under explore_outputs and benchmark (exclude this fresh-study directory).
Conservatively recover event/query/target ID fields, target lists and native
four-element target rows. Exclude recovered IDs plus every original development
target. Save files/hashes, excluded IDs and any parser gaps in the manifest.
The inventory is schema-based and cannot prove absence from every historical
artifact; do not claim an exhaustive globally untouched benchmark.

Sample a shuffled stream of at most 100 candidates without replacement from
the chronological final 15% after exclusions, target-selection seed 20261028.
Take the first 20 with at least 8 distinct root-neighborhood events, matching
the original pilot's structural eligibility. Lock full sampled candidate
histories/occurrences before gradients or new native predictions. No selection
by prediction correctness, logit, label, gradient or removal outcome.

The numerical adapter checks remain those already qualified: exact all-one
native identity to 1e-6, all occurrence counts, two derivative directions with
coarse epsilon=0.001 and unchanged tolerance 0.005+0.05*abs(derivative). If a
coarse check fails, BOTH epsilon=0.0001 and 0.00003 must pass. Preserve failures;
no query removal or numerical-policy retuning after outcomes.

## Fixed scores and costs

Original gradient: |g(ones)|, 1 backward/query.
The three equal-cost contextual methods use the EXACT SAME 16 vectors and
gradients as one another: a~Uniform([0.9,1.1]^n), seed 20261027+query_id.

- `agop_diagonal`: mean(g_i^2), the primary development-selected candidate.
- `mean_abs_gradient`: mean(|g_i|), the critical equal-cost reference.
- `mean_gradient`: |mean(g_i)|, the original contextual averaging reference.

Do not add IG or rank-2 variants to this narrow check. All methods produce
unsigned event-salience rankings with ascending event-ID ties. Contextual
methods each require 16 gradients if deployed separately; caching shares their
cost in this experiment. This checks whether squaring adds useful ranking
information beyond averaging gradient magnitudes at the same compute.

Save all scores/gradients before new native-removal evaluation. Reuse the
unchanged parent evaluate/audit implementation. Primary metric is equal-query
mean Spearman with absolute native leave-one-event-out logit changes.
Secondary curves remove the highest-ranked ceil(10%,25%,50%) of events and
measure absolute native logit changes. No prediction-flip success objective.

## Analysis and stopping

Primary paired differences are agop_diagonal minus original gradient and minus
mean_abs_gradient. Also report the mean_gradient comparison. Query-bootstrap
95% intervals: 5000 resamples, seed 20261027. A positive next-stage signal
requires BOTH primary mean differences >0 and BOTH interval lower bounds >0.
Keep this operational signal separate from broad confirmatory or SOTA claims;
no multiplicity-adjusted generalization claim. Report every method and metric.

20 queries, at most 240 candidate events/query, 17 backwards/query, 21 gated
forwards/query plus four per refined derivative direction. Native baseline
forwards add 20; common evaluation is limited by the inherited 6000-forward,
20-minute budget. Audit independently reloads the model and replays every
distinct evaluated native history; report audit calls separately. Check score
aggregation, actual ranked selections, input/code hashes and native identity.

Do not compare raw 0.83 development and new-target means as a method gain:
query difficulty changes. Only within-query method differences support the
new comparison. Stop after this fixed check, without widening a failed interval
through extra targets, extra seeds or a selected winning variant.
