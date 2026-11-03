# Locked four-setting validation of native message-gate AGOP

User requested all validation after the 20-query Wikipedia/TGAT fresh check.
This bounded extension covers Wikipedia/Reddit × TGAT/TGN, not every possible
TGNN, dataset, explainer, noise scale or event-selection objective.

## Scope, qualification and stopping

Keep released checkpoints, native float32 inference and recent-10 two-layer
sampling. No training or backbone repair. Gate each sampled historical message's
node/time/edge inputs by its shared event-ID amplitude. Gate zero is not structural
deletion. TGN holds the released earlier memory snapshot fixed: explanations are
conditional on memory, not explanations of historical memory formation. Verify
memory/last-update/messages unchanged and snapshot strictly earlier than queries.

Preflight already found a native Reddit/TGN gradient/finite-difference mismatch
and traced it to all-masked attention numerics. Preserve the diagnostic and native
source. Changing attention masking changes predictions, so that diagnostic is
not a qualified repaired baseline. Qualify ALL locked queries in each setting;
a failed setting is retained with all failures and gets no validated AGOP ranking
claim. Do not drop failing queries, silently repair the model, or loosen tolerance.

Numerical qualification: native all-one identity <=1e-6, independent occurrence
counts, native full-support identity <=1e-6, finite values, restored finder/state.
At all-one gates check largest-gradient coordinate plus one seeded random unit
direction. Also check the largest-gradient coordinate at the first context of
each of three fixed contextual seeds. Central differences epsilon=.001, tolerance
.005+.05*abs(autograd derivative). On coarse failure BOTH eps=.0001 and .00003
must pass the same tolerance. Thus five directions/query; all must pass. Preserve
coarse and refinement failures. Qualification is necessary, not proof of all
possible derivatives. Once the four settings and audits finish, stop.

## Prospective split and provenance

Inventory plan/selection/target/manifest JSON under explore_outputs and benchmark,
excluding this directory, with the previous fresh-check schema parser. Exclude
all recovered IDs, the previous development/fresh queries and diagnostic targets
141726 and 605202. Freshness is limited to this explicit inventory/schema.
From final chronological 15% use seed 20261030, shuffled at most 200 candidates,
first 20 with >=8 distinct root events for BOTH backbones and <=240 candidate
events for each backbone. Selection reads only graph structure, not predictions,
labels, importance or removal effects. Use the same 20 queries per dataset across
backbones, each with its complete native candidate history. Lock source, data,
checkpoint, inventory and plan hashes before qualification/scoring.

## Scores, budgets and comparisons

All events ranked by unsigned salience; ascending event-ID ties. Methods:
- gradient: |g(ones)|, one backward;
- mean_gradient: |mean(g)| over 16 contexts;
- mean_abs_gradient: mean(|g|) over exactly the same contexts;
- agop_diagonal: mean(g^2), primary candidate selected BEFORE this study;
- agop_rank2: sum of top-two eigenvalue-weighted squared coordinates, diagnostic;
- integrated_gradients: absolute 64-midpoint integral on zero-to-one message path;
- attention_sum: native attention averaged over heads, summed over occurrences;
- recent: event timestamp;
- random: average 32 fixed random rankings, never the best replicate.

Uniform [.9,1.1] contexts, seeds 20261027/20261037/20261047 plus query ID.
Compute contextual scores separately for each seed, average metrics, not gradients
or 48-context matrices; report every seed. Equal-compute comparisons use the SAME
16 gradients/seed. Report actual forward/backward cost and CPU timing; no equal
runtime claim against one gradient. Rank2, IG and attention are diagnostics,
not additional primary hypothesis searches. Save scores before removal outcomes.

## Evaluation and inference

Primary: equal-query mean Spearman between score and absolute native logit change
when that single candidate event is structurally removed with preserve-list
semantics. This is a deletion-effect alignment diagnostic, not label accuracy,
a causal assertion, or a counterfactual explanation success objective.
Secondary: remove top ceil(10%,25%,50%) events, report absolute native logit change.
Keep failures, undefined correlations, seed variability and all methods visible.
Native empty/full histories must match, cardinalities and selected ranking must
be checked, and a separately loaded model replays EVERY evaluated native set.

Primary contrasts are diagonal minus gradient and diagonal minus mean_abs_gradient
per qualified setting. Query bootstrap 10000 draws, seed 20261027, 95% intervals.
Also report conservative family intervals: Bonferroni over all 8 originally
planned setting×contrast tests (99.375% per contrast); unqualified settings do not
shrink that family. Seed repeats are not independent query samples. No new targets,
seeds, tuning or rank search after looking at results. No broad SOTA claim.

20 queries/setting; scoring <=30 minutes/setting, <=10000 native evaluation calls,
<=30 minutes/evaluation. Independent audit calls reported separately.
Official TempME/Shapley comparison is a connector-readiness audit unless original
trained artifacts and matching native model/evaluation semantics are available;
never label an untrained or substituted implementation an official baseline.
