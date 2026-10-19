# Endpoint reuse balance: feasibility-gated sampler intervention

2026-10-15. Authorized by the researcher's approval of the proposed controlled
balance intervention. Candidate-only, non-training. Anchor: completed
tgat_cancellation_balance/run_summary.json and its source/asset hashes, HEAD
54b635326c82fb6a4a5dc70fe52073c666aa0fe3 plus archived working-tree bytes.
Branch: exp/tgat-balance-intervention. Preserve all previous evidence and failures.

## Scientific question and interpretation

Does a controlled increase of cross-endpoint physical-history reuse balance
increase cancellation relative to an equally large sampler-content perturbation
that preserves balance? The previous positive predictor did not pass its complete
two-dataset gate (Reddit raw AUC .6403<.65). No threshold adjustment or prediction
rescue is authorized by this new experiment.

Use the previous balance experiment's100 existing queries per dataset, original
TGAT checkpoints, K10, zero node features, no-backfill, outside timestamp, same
target B and same semantic focal p. These are new interventions on examined
queries, not another prospective new-query replication. Never select B, swaps or
controls using full masked logits, gradient signs, route effects or old labels.

## Real-event candidate pool and structural feasibility

For each endpoint, retain the old root-window size. Pool is its next20 most recent
visible real events outside that old window, under the existing fixed outside
clock. Exclude the retimed/displaced boundary pair and B from incoming swaps.
One root membership swap on EACH endpoint; no invented edges, time shifts, model
parameter edit or activation mixing. Never remove B or the semantic focal packet's
root event. Every root membership remains visible and incident to that endpoint.
Lower neighborhoods are natively recomputed with the same override applied
consistently whenever (node,cutoff) equals a target root query.
All members are real and visible, but the forced top window can differ from the
unmodified recent-K sampler. This is a controlled sampler override, not proof
that a naturally occurring history edit realizes the same comparison. "Natural"
matching below means observed-event inputs, not unmodified sampler membership.

For every eligible B in the old targeted panel, count physical first-layer packets
containing B, excluding a neighbor packet whose own root event is B. Count K/V once.
Two swaps must preserve total physical path count and retain the same focal p.
Treatment must cross the old balance boundary .5 with abs(score change)>=.25,
where score=2min(n0,n1)/(n0+n1). Control makes the same two endpoint swaps while
preserving BOTH per-endpoint counts. Thus both T and C preserve total count.

Enumerate structure-only candidates; rank by sum of incoming recency ranks in
the20-event pools, then outgoing/incoming event-ID tuples. For EACH B, keep first
32 treatment pairs and first32 count-preserving control pairs. Do not extend pools,
candidate counts or change tie-breaks in response to feasibility/outcomes.

## Matching and one pair per query

Compute descriptors using unmasked native states and local first-layer B masks
only. No full-query deletion or direction-specific readout occurs in preparation.
For T and C match all FIVE quantities within2% relative difference, using
abs(x-y)/max(abs(x),abs(y),1e-12):
1. focal local-change L2 norm;
2. complement local-change pooled L2 norm;
3. target-root lower-state perturbation pooled L2 norm from old context;
4. top projected Key token perturbation pooled L2 norm from old context;
5. top projected Value token perturbation pooled L2 norm from old context.

Align retained top tokens by EVENT ID and each incoming token to its outgoing
slot before calculating Key/Value norms; use both endpoints. Do not match signed
effects, logits, gradients, cancellation labels or post-deletion readout vectors.
The same B and p hold pair frequency fixed. Full content, directions, attention
and time encodings are not individually identical; disclose remaining confounding.

Choose the first numeric eligible B with any matched T/C, then the pair with
smallest maximum relative discrepancy, sum discrepancy and deterministic IDs.
At most one triplet (old,T,C) per query. Record ALL structural coverage, candidate
truncation, failures and pre-caliper discrepancy distributions. Membership-based
score and exact path counts must reconstruct in native joint sampling. Per-endpoint
descriptor assembly is allowed only with native joint reconstruction checks.

Feasibility gate: >=30 matched queries out of100 on EACH dataset. If either fails,
STOP before any new full-query masked or path-effect outcomes on BOTH datasets.
Report a failed bounded design, not an absence of causality or universal
impossibility. Do not relax calipers, expand search, select favorable labels, or
substitute synthetic deletion-route activation redistribution: that would change
the meaning of the raw membership balance property. A future explicitly scoped
activation experiment can be proposed separately if natural matching fails.

## Conditional outcome experiment and locked direction

Only after both preparations finish, source/asset/protocol hashes and all selected
triplets are globally locked, AND coverage passes, run the conditional experiment.
First2 matched queries per dataset are smoke and remain in full evaluation.
All within-context routes have identical unmasked computation. Across old/T/C,
unmasked predictions can change.

Primary label: unchanged nonlinear exact physical-packet qualification: ep/ec
opposite and both abs>=.01; recursive blocking gain AND complete deletion-effect
blocking gain>=.01; >=2 physical packets/stable p. Keep direct top masking of B
in every p/complement/all intervention. Do not substitute opposite gradients.

For each chosen query, orient its paired contrast as sign(s_T-s_old)*(label_T-
label_C). Primary mean on matched queries must be>=.05 and bootstrap95% lower
bound>0 on BOTH datasets (10000 query draws,seed20261015). Also report raw signed
effects, gains, T/C transitions, original labels and increase/decrease strata.
Record direction failures rather than replacing cases. Limited case bootstrap
is descriptive because histories can overlap.

Secondary mechanism readout: at each context's B-direct-deletion anchor, apply
the already defined fixed-top-attention+fixed-LayerNorm/merger-ReLU/decoder-ReLU
conditional affine readout; keep lower computation native. Save exact common-space
packet coefficients/deltas, endpoint-summed signed effects and threshold-free
endpoint cancellation. Compare T vs C in the locked direction. This is conditional
evidence for opposing endpoint readouts, not a causal share or original-network
identity. Secondary signs cannot rescue a failed primary result.

## Integrity, budget and deliverables

Independent audit must reconstruct actual root/lower memberships, count balance,
visibility, semantic focal stability, all matching quantities, deterministic
selection, source provenance and coverage. Native unmasked replay<=1e-6 and
full/frozen/route clamp checks<=1e-5. Source archives, actual dirty anchor, configs,
input/asset hashes, tests, environment, commands, raw feasibility and outcomes,
Slurm accounting, report, SCIENTIFIC_CHANGELOG and COMPARABILITY updates retained.
No scientific bounds amended after observation. One candidate design only.

Budget:2 preparation jobs, optional2 outcome jobs;1 compute thread/job,<=60min/job,
<=6GiB actual RAM/job, no GPU/training/vendor edits/new cohort. Follow existing
Slurm memory-placeholder convention (no scheduler --mem request; audit actual RSS).

Source support: repo-local extracted exact-cancellation, balance and geometry
reports/code. Prior public-primary cancellation precedents: AtP*
(https://arxiv.org/abs/2403.00745), IOI(https://arxiv.org/abs/2211.00593),
Copy Suppression(https://aclanthology.org/2024.blackboxnlp-1.22/). Neither natural
sampler perturbations nor internal hybrids establish global novelty, training
origins, temporal specificity or generality to all TGNNs.
