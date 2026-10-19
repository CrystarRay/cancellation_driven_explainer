# TGAT early training: origin of opposing historical readouts

2026-10-15 local date. Candidate-only controlled retraining; original frozen
checkpoint training history is not recovered. Fixed1024 updates per arm,
2 datasets x3 paired seeds, same architecture/data/inputs/init/dropout/optimizer.
The fixed update budget corresponds to Wikipedia 6.61 training-set passes, Reddit 1.34 training-set passes; epoch exposure
is not equal across datasets, while it is identical within each seed pair.

- Task-specific increase in opposing-readout frequency gate: **FAIL**.
- Preregistered initialization-increase gate (each seed gains>=.20 in R): **FAIL**.
- Exact nonlinear functional-cancellation gate: **PASS**.
- Separate final normal-training rotation/When gate: **PASS**.

Each gate requires its own frozen criteria on BOTH datasets; none rescues another.
All per-seed results and early trajectories are retained, including unfavorable
initialization, null contrasts, incomplete training and failed gates.

The strict readout-frequency gate fails because Reddit seed202 has normal
R=.96875 versus shuffled R=.98524, violating the required positive contrast
in every seed. The initialization-increase gate also fails. In contrast, all
six normal runs meet the separately frozen functional qualification increase
criterion and the final rotation criterion. This supports a task-related
increase in strong functional cancellation within these probes, while stable
growth in sign-opposition frequency is not established by its full gate.

Initial R spans 0.372–0.970 across the six seed/dataset
pairs. Exact qualified cancellation is already present in 6/6
initializations (query fractions 0.031–0.125). Therefore
TGAT parameter training is not required for every instance of opposing readout
or cancellation in these fixed probes. This is evidence of pre-existing capacity,
not architectural necessity or a universal random-network prevalence estimate.
The paired training gates test additional task-related amplification/function.

The functional gate and readout-frequency gate answer different questions.
Functional qualification under the fixed raw-logit threshold can increase while
the stricter stable increase in sign-opposition frequency fails. Direction and
scale both change during training; no unique direction-mediated explanation is
claimed from these rates.

| Dataset | Initial qualified | Normal final qualified | Shuffled final qualified |
|---|---:|---:|---:|
| Wikipedia | 7.29% | 31.25% | 0.00% |
| Reddit | 7.29% | 33.33% | 0.00% |

These are descriptive means across3 seeds, each on the same32 queries, not96
independent training replications or population prevalence estimates.

## Primary readout result

R is the query-mean fraction of negative effective-coefficient cosines across
target endpoints, same packet role.32 fixed queries/Bs per dataset; coefficients
are the validated fixed-attention+fixed-LayerNorm/ReLU conditional readout in
shared hidden coordinates, anchored at direct B masking. It is activation/B
conditional, not a context-free parameter identity. Raw vectors, norms and
continuous cosine plus same-endpoint controls are retained in diagnostic files.

| Dataset | Seed | Validation AUC normal / shuffled | Initial R | Normal final R | Shuffled final R | Paired R contrast |
|---|---:|---:|---:|---:|---:|---:|
| Wikipedia | 101 | 0.961 / 0.469 | 0.775 | 1.000 | 0.003 | +0.997 |
| Wikipedia | 202 | 0.958 / 0.582 | 0.372 | 1.000 | 0.942 | +0.058 |
| Wikipedia | 303 | 0.960 / 0.558 | 0.965 | 1.000 | 0.978 | +0.022 |
| Reddit | 101 | 0.956 / 0.572 | 0.842 | 0.972 | 0.788 | +0.184 |
| Reddit | 202 | 0.961 / 0.592 | 0.402 | 0.969 | 0.985 | -0.016 |
| Reddit | 303 | 0.959 / 0.589 | 0.970 | 1.000 | 0.073 | +0.927 |

The protocol names the added increase gate `task-created`, but its mathematical
definition does not require low initial R. It cannot demonstrate creation from
an absent initial mechanism, even if its scalar gate passes. This naming limitation
is disclosed in the [interpretation note](runs/tgat_training_origin/INTERPRETATION_NOTE.md);
all frozen calculations and gate keys remain unchanged.

Amplification requires all3 normal final validation AUC>=.75 and paired AUC gap
>=.10;>=24 defined queries in all0/final arms; every normal final R>=.70; all3
normal-minus-shuffled R contrasts>0 with mean>=.15, BOTH datasets. The initialization-increase gate also
requires each seed's normal final R-initial R>=.20. Three seeds are experimental
replications; queries do not increase the number of independent training runs.
No pooled significance or posthoc seed/subgroup/checkpoint selection is used.

| Dataset | Seed | Continuous cosine: initial / normal / shuffled | Median coefficient norm: initial / normal / shuffled |
|---|---:|---:|---:|
| Wikipedia | 101 | -0.092 / -0.535 / 0.218 | 0.0501 / 0.0710 / 0.0019 |
| Wikipedia | 202 | 0.027 / -0.520 / -0.055 | 0.0412 / 0.0791 / 0.0024 |
| Wikipedia | 303 | -0.154 / -0.543 / -0.356 | 0.0455 / 0.0804 / 0.0025 |
| Reddit | 101 | -0.117 / -0.497 / -0.080 | 0.0476 / 0.0797 / 0.0020 |
| Reddit | 202 | 0.016 / -0.457 / -0.152 | 0.0382 / 0.0889 / 0.0022 |
| Reddit | 303 | -0.167 / -0.519 / 0.124 | 0.0427 / 0.0905 / 0.0015 |

Sign-opposition frequency R can already be high at initialization with a weak
negative cosine. Shuffled training can retain sign opposition while coefficients
become small. These preplanned descriptive controls prevent conflating sign,
angular strength, absolute effect magnitude and task-created existence. They do
not replace any failed primary gate or independently identify a norm-mediated cause.

## Functional cancellation and When boundary

| Dataset | Seed | Initial qualified fraction | Normal final | Shuffled final | Defined normal rotations | Normal high-minus-low |
|---|---:|---:|---:|---:|---:|---:|
| Wikipedia | 101 | 0.125 | 0.375 | 0.000 | 32/32 | +0.156 |
| Wikipedia | 202 | 0.031 | 0.219 | 0.000 | 32/32 | +0.125 |
| Wikipedia | 303 | 0.062 | 0.344 | 0.000 | 32/32 | +0.312 |
| Reddit | 101 | 0.062 | 0.250 | 0.000 | 32/32 | +0.156 |
| Reddit | 202 | 0.094 | 0.344 | 0.000 | 32/32 | +0.125 |
| Reddit | 303 | 0.062 | 0.406 | 0.000 | 32/32 | +0.250 |

The original nonlinear qualification uses opposite physical-p/complement effects
with abs>=.01 and both recursive/complete-effect blocking gains>=.01, with the
same fixed semantic focal p. Functional pass requires each normal final fraction
to exceed both initialization and final shuffled fractions by>=.10, BOTH sets.
These raw qualification rates are logit-scale sensitive; coefficient norms are
reported, so functional changes cannot be attributed to direction alone.

The separate When test aligns/opposes endpoint sums by one orthogonal map on
all physical local B-deletion changes at the non-focal endpoint, keeping each
packet norm, within-endpoint Gram, membership/direct mask/baseline and focal dp.
Full nonlinear top computation and native clamps are replayed. Passing requires
>=24 defined cases per final normal seed, all3 high-minus-low contrasts>0 and
mean>=.05, BOTH sets. These are activation hybrids, not natural-history edits.
Initialization/shuffled trajectories are fully reported; a final effect does not
imply absence at initialization or rescue failed prospective prediction.

## Training design and chronology

The source lookup found upstream Adam1e-4,70/85% temporal split,10% node holdout,
BCE positive+uniform-destination-negative,dropout.1. train.sh requestsK10 but
learn_edge.py omits passing num_neighbors, so constructor default20 applies there.
Released original run logs, exact seed and intermediate states are missing.
This experiment explicitly uses current diagnostic K10,2 layers/heads,172-wide
zero node/real edge features, FP32,bs512,1024 fixed updates; no convergence claim.
Sorted deterministic node selection and correct final partial batch are declared
changes from upstream's ordering/slicing. It is not trusted original reproduction.

A global source/asset/split/batch/negative/random-label/query lock predates all
training/trajectory outputs. Normal and balanced within-batch randomized
supervision share exact initialization, input schedule and per-update seeded
dropout. Fixed checkpoints0,1,8,64,256,1024; optimizer and RNG states retained.
Held-out512 positive queries plus fixed uniform negatives per validation/test
split are diagnostic only. No weight selection, early stopping or tuning.
Uniform negatives can include real edges, preserving that source limitation.

Mechanism cases are the first32 membership-eligible cases from the OLD examined
development cohort. B selection uses endpoint counts/shared roles and numeric IDs,
focal p uses(group,row), no trained norm/effect/label. Same query/B/windows/focal
across all trajectories. Existing targeted retained windows and conditional
cohort limits apply. Released weights are measured on these same probes only
as descriptive references, not provenance-matched trajectory endpoints.

## Meaning and limits

A real-versus-random-supervision difference isolates a training-objective change
conditional on this model/data/optimizer/budget. It does not identify which link
structure drives it or prove mediation by a particular learned parameter block.
Architecture/random initialization can already yield opposing paths; a failed
created gate must remain failure. Six saved times only locate behavior between
snapshots. Early training and three seeds cannot establish universal origins,
convergence, temporal specificity, architecture transfer or literature novelty.
Prior overlap/count/coherence predictive failures remain unchanged.

## Integrity

Six dedicated implementation checks plus92 prior regressions. Independent audit
checks source/assets, split and schedule/label balance, exclusion of held-out
loss targets, paired initial parameter and dropout RNG identity, checkpoint/
optimizer integrity, all raw labels/gains, all coefficient cosine summaries,
rotation invariants and performance AUC arithmetic. Native fresh diagnostic
replays: 144; raw role cases recomputed:
2368; checkpoints audited:72.
Unmasked/native bounds1e-6/1e-5, float64 rotation Gram1e-10, injected norm1e-5.
GPU/CPU command/environment/actual Slurm accounting and source archive retained;
model/vendor/previous evidence untouched.

Operational deviation: only one requested H2003g71GB slice was available.
Unstarted tasks were cancelled and resubmitted unchanged on smaller H2001g35GB
slices, retaining identical hardware within each pair and the maximum3-GPU
concurrency/budget. The original seed101 Wikipedia pair used3g. This pre-mechanism
resource decision, all cancelled-job accounting and the unchanged scientific lock
are preserved in the [resource record](runs/tgat_training_origin/RESOURCE_DEVIATION.md).
Exact floating-point trajectories across different MIG sizes are not asserted.

- [Frozen protocol](PREREG_TGAT_TRAINING_ORIGIN.md)
- [Global training/probe lock](results/tgat_training_origin_lock.json)
- [Analysis](results/tgat_training_origin_analysis.json), [audit](results/tgat_training_origin_audit.json)
- [Experiment](runs/tgat_training_origin/experiment.py), [independent audit source](runs/tgat_training_origin/audit.py)
- [Commands](runs/tgat_training_origin/command.sh), [run summary](runs/tgat_training_origin/run_summary.json)
- [Trajectory figure PNG](TGAT_TRAINING_ORIGIN.png), [PDF](TGAT_TRAINING_ORIGIN.pdf)
- [Continuous cosine/norm figure PNG](TGAT_TRAINING_READOUT_GEOMETRY.png), [PDF](TGAT_TRAINING_READOUT_GEOMETRY.pdf)
