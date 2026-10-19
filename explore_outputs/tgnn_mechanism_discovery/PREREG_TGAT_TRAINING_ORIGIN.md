# Early-training origin of opposing historical readouts

2026-10-15. Explicit user authorization: Why primary, When as a boundary check.
Candidate-only controlled retraining, not trusted recovery of the released
checkpoints' original training trajectory. Branch exp/tgat-training-origin;
anchor dirty HEAD54b6353 plus actual source archives, original assets and the
completed history-coherence/balance-support evidence. Prior results stay frozen.

## Source and scientific scope

Read-only local upstream learn_edge.py uses a70/85% time split,10% held-out nodes,
Adam1e-4, BCE positive+uniform-destination-negative and two-layer/two-head TGAT.
train.sh requests bs512,10 epochs,n_degree10, but learn_edge.py does NOT pass
num_neighbors to TGAN (default20). Released checkpoint execution logs, seed and
intermediate states are missing. Weight shapes cannot establish dropout or K.
Therefore do NOT call this an exact original-training reproduction.

Use current diagnostic architecture explicitly K10, two layers/heads,prod/time/
attn, original zero node and172-dimensional edge features. Training dropout.1,
evaluation0 through model.eval(). Original sampler/vendor unchanged. Train on
70% temporal frame after deterministically withholding10% nodes from later
participants, sorted IDs with split RNG2020. Evaluate on full graph under strict
past visibility. Known upstream skipped-last-row slicing and unspecified set
ordering are not reproduced; all such differences are disclosed.

Budget: six paired GPU training jobs (2 datasets x3 seeds101,202,303), each
normal AND shuffled-supervision arm,1024 updates/arm,bs512 (partial final batch
kept),Adam lr1e-4,FP32,<=20min/job,1 H2003g71GB MIG/job,max3 simultaneous jobs,
<=8GiB observed host RAM/job,<=8GiB CUDA allocated. Two CPU diagnostic jobs,
<=20min/job,1 compute thread each. One eight-update throughput calibration has
already run (median.144sec/update,1.89GB CUDA); no mechanism readout was inspected.
This is a bounded EARLY-training experiment, not an assertion of convergence;
no extension, seed substitution or checkpoint selection after mechanism access.

## Frozen paired training and probes

Before ANY trajectory training/measurement, globally lock source/assets, split,
all minibatch memberships, negative destinations and randomized labels for all
six pairs. Traverse independent per-epoch permutations; keep the last partial
batch. Normal labels1 for observed,0 for sampled negatives. Shuffled arm permutes
the2b labels within each batch, preserving exact balance; re-randomize each visit.
Negative sampler intentionally retains upstream's possibility of false negatives.
Keep initialization, input order/negatives, optimizer settings and per-update
seeded dropout identical between arms. Separate RNGs prevent supervision from
changing inputs or dropout; initialization parameter digests must match exactly.
No graph edits, test-edge losses or interventions during training.

Save steps0,1,8,64,256,1024, including model AND optimizer/RNG state. No early
stopping or tuning. Record validation/test performance at these same checkpoints
on512 preselected positives plus fixed uniform negatives per split, not used to
select weights. Native strict-past histories may contain prior validation/test
events, as in the original temporal-stream inference; training graph never does.

Fixed mechanism queries: use already examined cancellation_condition development
cohort100/dataset. In stored query order, take first32 with a retained B having
physical packets on BOTH endpoints AND a shared packet role (root/root or
neighbor/neighbor). Select B by decreasing minimum endpoint packet count, then
decreasing total count, then numeric ID. Focal p is first physical packet in
(group,row) order. All selection uses membership ONLY, no old/local norm, logit,
gradient, effect, trained readout or new checkpoint. Old retained windows/panel
inherit the existing targeted context design; this remains a conditional cohort.
Same query/B/windows/focal for ALL checkpoints/arms/seeds. No checkpoint-adaptive
focal choice. Require32 cases before any mechanism output; no case substitution.

## Measurements and independent gates

For each fixed query/B, reconstruct the previously validated fixed-top-attention
+fixed-LayerNorm/merger-ReLU/decoder-ReLU effective packet coefficients in common
hidden coordinates, anchored at direct B masking. Save actual weights/deltas,
not only summary metrics. Primary R: query-mean fraction of negative coefficient
cosines over CROSS-ENDPOINT,SAME-ROLE pairs. Exclude norm products<=1e-12;
report defined coverage/norms, continuous mean cosine, same-endpoint/same-role
control, all signs and all seeds. This is a B-dependent conditional effective
readout, not a context-free trained weight identity.

A learned task-specific readout amplification gate requires, on BOTH datasets:
all3 normal final validation AUC>=.75 and normal-minus-shuffled AUC>=.10;
>=24 defined queries in every arm/seed at0/final; every normal final R>=.70;
all3 paired(normal final R-shuffled final R)>0 and their mean>=.15.
An additional stronger task-CREATED gate also requires every seed's normal
final R-initial R>=.20 on BOTH datasets. Failure of the stronger gate cannot
be called emergence from an absent initial mechanism. Report all failed items.
Do not replace a failed R definition by inverse cosine or a passing subgroup.
Three seeds are units of experimental replication;32 queries are not independent
training runs. Report per-seed results and descriptive means, no inflated pooled
significance or posthoc crossing-time claims. Any first threshold crossing is
only among the six saved steps, not the exact onset update or causal mediation.

Separately measure original exact nonlinear physical p/complement qualified
cancellation at all checkpoints: opposite ep/ec with both abs>=.01, recursive
and complete-effect blocking gains>=.01,>=2 packets/stable fixed p. Same native
full/route checks; measure readout norms because raw qualification is scale
sensitive. Functional gate: on BOTH sets, every seed's final normal query fraction
minus initial AND minus final shuffled fraction>=.10. Keep separate from R gate.

When boundary: repeat the previously frozen high/low orthogonal rotation on
EVERY fixed B with two nonzero endpoint history-change sums (norm>1e-12).
Keep focal endpoint fixed; one Householder map on all physical deletion changes
of the other endpoint. Same packet norms/intra-endpoint Gram, membership,
direct B mask,unmasked baseline and focal dp. Recompute complete nonlinear top
and native clamps. Save all defined/missing cases and high/low qualifications.
When gate on BOTH sets: final normal>=24 defined cases/seed, all3 paired
high-minus-low qualification means>0 and their average>=.05. Compare trajectories
and shuffled/init descriptively; no assertion that a passing effect is absent
at initialization. Activation hybrids need not be reachable natural histories.
This does not reopen the failed prospective natural-history prediction gate.

Numerics: unmasked identity<=1e-6; full/native route/clamp<=1e-5; float64 orthogonal
Gram relative error<=1e-10; injected float32 norm relative error<=1e-5. Report
errors rather than relaxing bounds after outcomes. All metrics/gates are fixed
here. Audit raw labels/gains, pair cosines, weights/norms, training split/schedule/
label balance/no-leakage, initialization/checkpoint hashes, native replay spots,
full-cohort rotation invariants and arithmetic. Source/asset/lock checks plus
actual source archives, all logs/checkpoints, commands, environment, accounting,
regression/dedicated checks, report, figures and scientific/comparability updates.

## Interpretation limits

Paired randomized supervision is an intervention on a training objective, conditional
on this architecture/data/sampler/optimizer/budget; it does not identify which
part of real-world link structure is responsible. An early-training contrast
cannot explain the released model's exact history or establish convergence.
Architecture/random initialization may already yield opposing paths; this is a
live alternative and a failed created gate must be retained. Qualified rates
also change with scale. No unique mechanism, architecture-general, temporal-
specific, novelty or external-replication claim follows. Source support is
repo-local extracted training code and exact/geometry/coherence evidence; no
new literature-completeness assertion. Why remains partial unless its gates pass.
