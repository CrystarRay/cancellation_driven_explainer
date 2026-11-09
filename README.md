# TGNN Mechanism Discovery

**2026-11-08: Native MemExplainer KL is now the primary evaluation.**
On the same 20 consecutive native targets with full candidate pools and keep3,
iterative AGOP scores mean KL **0.008300**, native MemExplainer **0.064789**,
and random8 **0.025099** (lower is better). Replay acceptance and random
best-of-budget selection also use the native KL, including its clipping rules.
The iterative method beats MemExplainer on all 20 targets. Frozen-AGOP iteration
scores **0.004002**, and random matched to all required replays **0.006356**;
a refitting or compute-efficiency advantage is not established.
The literal native evaluator checks all retained winners. Unavailable MOSEK is
replaced by exact enumeration of the same native subset objective.
See the [KL report](explore_outputs/agop_iterative_native_v1/runs/native20_kl/REPORT.md)
and [running instructions](explore_outputs/agop_iterative_native_v1/README.md).
The earlier probability-acceptance experiment is preserved separately.

**2026-11-08: Iterative pre-encoder → logit AGOP is implemented on main.**
On 18 reused cases, four rounds reached the keep3-of8 oracle, with mean
probability error 23.177 pp versus 25.728 for the original one-round search,
34.932 for restricted native MemExplainer and 27.003 for random8. Frozen-AGOP
iteration scored 23.397; random matched to total replay calls scored 23.254.
The small extra refitting benefit and compute limits are documented in the
[pilot report](explore_outputs/agop_iterative_v1/runs/pilot18/REPORT.md) and
[implementation instructions](explore_outputs/agop_iterative_v1/README.md).

**2026-11-03: AGOP memory-geometry studies and native MemExplainer comparison.**
The full-history diagnostic found 95.17% held-out gradient-energy coverage
for a mean-plus-residual 8D space on 20 nodes, versus 74.96% for a matched
random control. The subsequent 60-query event-explanation comparison has mixed
results and does not establish a stable advantage over native MemExplainer.
Start with the [short English explanation](explore_outputs/agop_geometry_documentation_v1/summary_en.pdf),
[editable TeX](explore_outputs/agop_geometry_documentation_v1/summary_en.tex), or
[speaking script](explore_outputs/agop_geometry_documentation_v1/talk_script_en.txt).
The [AGOP research index](explore_outputs/AGOP_RESEARCH.md) links the experiments,
full tables, diagnostics, and local artifact inventory.


The Git repository contains code, configurations, reports, figures, and smaller
experimental results. Additional research files are available through the
[supplementary artifacts release](https://github.com/CrystarRay/cancellation_driven_explainer/releases/tag/artifacts-v1):
5,100 files totaling approximately 7.38 GiB uncompressed, distributed across six
archives totaling approximately 2.37 GiB. These include datasets, model weights,
large raw results, detailed run records, third-party source code, and papers.
The repository is currently private; downloads require access permissions.
The [artifact manifest](LOCAL_ARTIFACTS.json) records download URLs, SHA-256
hashes for individual files and archives, and versions of external source
repositories. Git internals, virtual environments, Python caches, local settings,
and credentials are excluded from the supplementary archives. See `.gitignore`
for the repository's exclusion rules.

Run the following commands from the repository root to download, verify, and
restore the original relative paths. GitHub CLI authentication is required:

```bash
artifact_dir=$(mktemp -d)
gh release download artifacts-v1 --repo CrystarRay/cancellation_driven_explainer \
  --dir "$artifact_dir" --pattern '*.tar.gz' --pattern SHA256SUMS --pattern LOCAL_ARTIFACTS.json
(cd "$artifact_dir" && sha256sum -c SHA256SUMS) &&
  for archive in "$artifact_dir"/*.tar.gz; do tar -xzf "$archive" -C . || break; done
```

**2026-10-18: The research viability review is complete; it recommends pausing
new experiments on the cancellation research line.** Existing evidence for
cancellation along native computation paths, predictive signals from historical
balance, and local gains from pair selection remains intact. A targeted
literature review identified prior work on general cancellation, path
explanations, and black-box TGNN non-identifiability. A distinct temporal
principle, training origin, or consistent application benefit has not been
established. This review ran no new experiments and does not establish that the
phenomenon lacks value. See the
[full assessment and conditions for resuming the work](explore_outputs/tgnn_mechanism_discovery/research_viability_20261018/REPORT_ZH.md).

**2026-10-18: The diagnostic validation of cancellation's context sensitivity did
not pass.** With TGAT frozen, each dataset used 40 existing targets for development
and 60 new targets for holdout evaluation. There were 60 eligible Wikipedia
targets and 59 eligible Reddit targets, totaling 1383 event–query pairs. The task
was to predict how an event's deletion effect changes when other historical
events are masked. Relative to a control that includes path magnitudes, adding
cancellation features gave MSE reductions for linear/tree models of
−0.04%/−0.41% on Wikipedia and +0.54%/−0.22% on Reddit; all four paired 95%
intervals included 0. This does not establish additional diagnostic value
from cancellation and is not a test of error rate or fidelity. Predictions were
locked in advance, and the native replay audit passed. After the original
sampling pool was exhausted, endpoint selection order was adjusted before any
new scoring, while retaining target/context exclusions. Failed attempts and the
adjustment are disclosed. See the
[full diagnostic report](explore_outputs/tgnn_mechanism_discovery/context_diagnostic_v1/REPORT.md).

**2026-10-18: Cross-dataset/model validation did not achieve wins in all four
settings.** Using QIEA's native pretrained weights, deletion-only counterfactual
(CF) comparisons covered Wikipedia/Reddit × TGAT/TGN, with 10 development cases
and 10 fixed validation cases per setting. Both candidates—exact joint-effect
correction and search-budget allocation by deletion size—are retained. The latest
fixed version achieved validation fidelity of 22.57/74.10/36.36/45.18 percentage
points (pp), versus native QIEA's 30.87/72.85/42.50/69.62. Only Reddit–TGAT had a
mean exceeding all four existing competitors. The earlier Wikipedia–TGAT lead
did not replicate on the new 10 cases, so consistent state-of-the-art (SOTA)
superiority cannot be claimed. Explanations in the tables passed independent
native replay. Both versions share the validation set; selecting a version based
on validation results cannot be described as blind testing. See the
[full cross-model tables and audit](explore_outputs/tgnn_sota_comparison/runs/qiea_cross_model_v2/REPORT.md)
and the [first round and failure analysis](explore_outputs/tgnn_sota_comparison/runs/qiea_cross_model_v1/REPORT.md).

**2026-10-18: The first mechanism-guided combination search is complete.**
The scorer and native deletion protocol were held fixed while adding beam4,
two-event expansions, and replacements. On another fixed set of 10 cases, the
new version achieved 35.20 pp, the old version 33.64 pp, and a single-event
additive control with the same search 27.80 pp; native QIEA achieved 33.79 pp.
The paired interval against the additive control was positive, but intervals for
the search improvement and the comparison with QIEA still included 0.
Consistently beating SOTA cannot be claimed. Independent replay passed for 100
explanations. See the
[combination-search report](explore_outputs/tgnn_sota_comparison/runs/qiea_combination_v1/REPORT.md).

**2026-10-18: As requested, evaluation switched to a copied native QIEA-TGX
implementation and deletion-only explanations.** A native 10-target
Wikipedia/TGAT pilot reused pretrained weights, and 50 explanations from 5
methods were independently replayed. Our method's fidelity was 35.48 pp, below
native QIEA's 39.14 pp and GreeDy's 39.33 pp. CoDy uses an explicitly disclosed
adaptation to the QIEA model and deletion budget; the TGNNSHAP interface for this
host remains incomplete. See the
[native 10-case report](explore_outputs/tgnn_sota_comparison/runs/qiea_native_deletion_pilot10_v2/REPORT.md)
and the [standalone framework entry point](explore_outputs/tgnn_sota_comparison/qiea_native/README.md).

A new application direction is a **signed pairwise interaction explainer** based
on cancellation of historical effects. In a TGAT candidate experiment with six
fixed events and 40 target queries, pair-deletion prediction and counterfactual
pair selection passed the predefined criteria on both Wikipedia and Reddit
against a single-event additive control with the same budget. Factual pair
selection passed only on Reddit. This is not a broad explainer performance
claim under a protocol matched to QIEA or TempME. See the
[candidate explainer report](explore_outputs/tgnn_mechanism_discovery/TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md).

The latest controlled factor decomposition reused 18 existing checkpoints with
no new training. A stable contribution of direction to normalized cancellation:
FAIL. A contribution of readout magnitude to the conditional strong recursive
cancellation rate: PASS. A contribution of the historical-representation
interface to the full nonlinear strong-cancellation rate: PASS. Post-training
functional gains cannot primarily be attributed to more opposing directions;
on Wikipedia, the full strong-cancellation rate increased while mean normalized
cancellation decreased. See the
[training-factor report](explore_outputs/tgnn_mechanism_discovery/TGAT_TRAINING_FACTORS_REPORT.md).

The latest experiment on why cancellation arises used 1024 updates and 3
seeds per dataset. Runs with normal and shuffled supervision shared
initialization, inputs, and dropout. Readouts, full cancellation, and directional
interventions were tracked on the same 32 queries. A consistent increase in the
fraction of opposing readouts: FAIL. An increase in R of >=.20 relative to
initialization: FAIL. An increase in full nonlinear strong cancellation: PASS.
The final directional intervention: PASS. This is bounded early retraining;
the original weights' training logs are incomplete, so it is not a reproduction
of their original training trajectory. See the
[training-origin report](explore_outputs/tgnn_mechanism_discovery/TGAT_TRAINING_ORIGIN_REPORT.md).

An earlier controlled experiment on when cancellation occurs performed one real
event-sampling replacement at each endpoint. With path counts fixed and five
magnitude measures matched within <=2%, only 11/100 Wikipedia and 5/100 Reddit
queries qualified. The paired-coverage gate failed, so no effect test was run.
This is a feasibility result. See the
[intervention feasibility report](explore_outputs/tgnn_mechanism_discovery/TGAT_BALANCE_INTERVENTION_REPORT.md).

An earlier test of occurrence conditions used 100+100 new cases. Balance in
historical reuse across prediction endpoints did not pass the predefined
condition criteria on both datasets; the positively oriented score had
AUROC=0.6701/0.6403. Replication of the cancellation mechanism and prediction of
its occurrence conditions are reported separately. See the
[cross-endpoint reuse report](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_BALANCE_REPORT.md).

A plain-language progress summary is available in
[Section 29 of the research handoff: What we currently know](RESEARCH_HANDOFF_ZH.md).
It covers the validated phenomena, how cancellation arises, and unresolved
questions about why, when, and generalization.

This repository originally supported controlled diagnosis of how TGNNs use
historical information. It now uses that mechanism evidence to explore new
explainer candidates, without reusing claims from the earlier Operation-Aware
project. The 2026-10-13 closure confirmed two behaviors with explicit scopes:
**Sampling-Gated Historical Dependency Recomposition** in frozen TGAT and
**Memory–Neighborhood Interference** under a frozen TGN replay estimand.

A matched TGN sampling-recomposition replication was added on 2026-10-14. It
used the same 100 targets and complete event panels, equal-amplitude timing
controls, no backfill, and exclusion of the boundary event pair. TGN's median
excess was 0.01234, with interval [0.00192, 0.04207] and 72/100 positive cases.
There is a signal, but **the full replication gate requiring median ≥0.10 did
not pass**. The strictly retained-event median was 0.00707, with 69/100 positive
cases. This provides limited cross-model support; the strong, consistent TGAT
recomposition result cannot be generalized to all TGNNs. See the
[TGN sampling-recomposition report](explore_outputs/tgnn_mechanism_discovery/TGN_BOUNDARY100_REPORT.md).

A [query-path diagnostic](explore_outputs/tgnn_mechanism_discovery/WHY_QUERY_PATHS_REPORT.md)
was added on 2026-10-16. On 20 existing frozen cases from each of
Wikipedia/Reddit, it separated the root query's attention-score,
pre-LayerNorm residual, and merger-skip routes. Merger skip had positive
restoration evidence in both settings; superiority of a single route was not
confirmed across settings. Material recomposition remained under a fixed affine
decoder, while the decoder residual was also substantial. Numerical gates,
arithmetic audits, and 39/39 regression checks passed. These are exploratory
constraints on the mechanism, not evidence of a unique natural mechanism or an
independent holdout result.

A [follow-up affine factorial experiment](explore_outputs/tgnn_mechanism_discovery/WHY_AFFINE_FACTORIAL_REPORT.md)
was completed the same day. With the final decoder's nonlinearity removed,
packet×query deletion-response interactions exceeded the predefined numerical
floor in all of the same 40 cases, supporting the formation of some interactions
inside the top root module. The final decoder also substantially modulates the
interactions. The relative roles of softmax, LayerNorm, and the merger, along
with prospectively predictable occurrence conditions, remain unresolved.

An earlier investigation of why TGAT recomposition occurs added a 100-case
path decomposition on each of Wikipedia and Reddit. Candidate Value-only
transplants produced positive restoration in 88/100 and 85/100 cases, with
median distance reductions of 0.05048/0.03647. Aggregate intervals for Key-only
and pure projected-Query-only transplants both included zero. The old
`root_query` patch simultaneously changed the Query, attention residual, and
merger input; the new experiment separates them. Normalized aggregation itself
can generate this type of context dependence. Sufficient computation paths have
been localized, but a unique mechanism has not been established. See the
[TGAT path-mechanism report](explore_outputs/tgnn_mechanism_discovery/TGAT_WHY_PATHS_REPORT.md).

A prospective TGAT strength-prediction experiment used 100 entirely new contexts
per dataset. Historical message contrast measured before the crossing correlated
with recomposition strength, with Spearman rho=0.5206/0.4160, passing the
predefined prediction criteria on both datasets. However, full token contrast
also predicted strength, and intervals for regression-error improvements from
adding historical information included zero. An explanation specific to
historical organization is therefore not supported. All predictions were locked
before the new outcomes; 41/41 checks and an independent arithmetic audit passed.
See the [historical-property prediction report](explore_outputs/tgnn_mechanism_discovery/TGAT_HISTORY_PREDICTION_REPORT.md).

A subsequent historical-organization intervention changed event–lag pairings in
the lower history for 70/100 Wikipedia and 81/100 Reddit cases, while matching
Value/Key replacement-gap magnitudes within ≤2%. Median raw interaction in the
full TGAT was 0.00710/0.00583 logit/readout, below the predefined 0.01 magnitude
threshold. Magnitude increments relative to the frozen-message comparator were
0.00075/0.00096 and did not pass the amplification gate. Event-level interaction
vectors still showed control-adjusted differences; similar magnitudes do not
establish that historical paths are irrelevant. All 45/45 checks and the
arithmetic audit passed. See the
[organization-intervention report](explore_outputs/tgnn_mechanism_discovery/TGAT_ORGANIZATION_MATCH_REPORT.md).

A signed historical-path prediction experiment used 100 entirely new contexts
per dataset. Local Jacobian predictions and intervention targets were locked
before measuring full deletion outcomes. Directional accuracy for the historical
path residual R was 88.9%/89.8%; accuracy for the full signed crossing change was
91.2%/93.6%. Using Value alone to predict R achieved only 65.1%/35.3%. Natural
direction gates passed on both datasets, but preselected reversal interventions
succeeded in only 10/43 and 10/42 cases; directional-intervention gates failed on
both. These predictions use outside/inside baselines and local historical
deletion computations: **they are neither simple occurrence conditions derived
from the original history nor outside-only predictions**. All 51/51 checks,
4 smoke repeats, and an independent arithmetic audit passed. See the
[path-direction report](explore_outputs/tgnn_mechanism_discovery/TGAT_PATH_DIRECTION_REPORT.md).

On 2026-10-15, an aggressive four-cell falsification experiment separated root
admission from timing changes on the existing 100+100 contexts. Replacing the
same event while holding time fixed produced full effect-change vectors with
median cosine similarity of 0.9911/0.9946 to natural crossing. After subtracting
equal-amplitude timing controls, median recursive gate×clock interactions were
−0.000089/−0.000083, with both intervals including zero. Both gates for a strong
specific effect failed. As agreed in advance, this claim was no longer pursued,
and no new 100+100 condition-prediction experiment was started. A bounded oracle
analysis also considered at most 64 candidates without relaxing norm calipers;
only 35/100 and 25/100 cases had some event B whose effect could be reversed.
This is a post-hoc capability diagnostic, not a prediction success rate. All
58/58 checks, 8 smoke repeats, and an independent audit passed. See the
[four-cell control and reversal-diagnostic report](explore_outputs/tgnn_mechanism_discovery/TGAT_GATE_CLOCK_REPORT.md).

With new authorization, the study then examined cancellation between reused
historical paths, without restarting the claim of a time-specific effect. Exact
physical-packet interventions were completed on 200 existing and 200 new
contexts. Among the new Wikipedia/Reddit contexts, 95/100 and 76/100 queries
showed qualifying cancellation; query-weighted proportions among eligible
event–query measurements were 26.6%/24.0%. Blocking one path group when deleting
B could increase the magnitude of B's full deletion effect by ≥.01 logit,
while indirect effects through the two groups had opposite signs. All 67 checks
and the independent audit passed. Replacing a neighbor while holding time fixed
changed cancellation status in 70/57 new queries. However, the predefined
condition that greater surrounding-history overlap predicts cancellation failed:
AUC=.438/.466, and intervals for Brier-score gains after controlling for
frequency, path count, and change magnitude included zero. This supports a
specific conditional computation behavior, but not a reliable, simple occurrence
condition or cross-architecture novelty claim. See the
[exact-cancellation and new-case report](explore_outputs/tgnn_mechanism_discovery/TGAT_EXACT_CANCELLATION_REPORT.md).

A subsequent authorized decomposition separated top-level attention, content,
and root bypass. The previous new 100+100 contexts served as development data,
and another 100+100 previously unused contexts/targets were selected for
replication. All 8 W/V/R combinations were evaluated using the same p,
complement, and all physical packets under the same fixed-clock old/new
contexts. On Wikipedia, fixed-attention retention was 68.2% [61.8,74.2] and
attention-only retention was 23.0% [17.5,28.7]; on Reddit, the corresponding values
were 62.3% [53.8,70.9] and 15.4% [9.8,21.5]. The three channels are the top-level
attention distribution, neighbor Value content, and root residual+merger;
changes entering the Query from the root are assigned to W. Only top-level
weights are frozen; lower-level attention is recomputed normally. Retention is
not a causal contribution share. All 71 checks and an independent audit passed.
See the [top-level channel-decomposition report](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_CHANNELS_REPORT.md).

All combinations of freezing LayerNorm, merger-ReLU, and decoder-ReLU were then
evaluated, with both normal and fixed top-level attention, on the existing 400
queries. Under fixed top-level attention and additionally fixed L/M/D, retention
of the original fixed-attention cancellation in the same direction was
85.6% [80.9,89.9] on Wikipedia and 85.5% [79.4,91.0] on Reddit. Same-direction
retention requires both the original qualified status and the signs of p/c to
be preserved; it is not a causal share. These are new intervention results on
existing cohorts, not another replication on new samples. All 75 checks, raw
result audits, and independent analytical-coefficient checks after native
capture passed. See the
[downstream-nonlinearity decomposition report](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_NONLINEARITY_REPORT.md).

The latest geometry experiment performed a 2×2 norm-preserving intervention on
history-change direction × effective-readout direction, using the same 400
queries in the fixed-attention+LMD model. On Wikipedia, aligning historical
directions retained 58.9% [51.9,65.9], while aligning readout directions retained
28.5% [22.3,35.2]. On Reddit, the corresponding values were 58.5% [49.2,67.8] and
36.3% [27.0,46.1]. The main path effect was preserved; magnitude controls and a
threshold-free opposite-sign metric are retained. Alternative directions gave
the same ordering but different proportions, so this is not claimed to be a
unique or universally necessary mechanism. All 81 tests, all 53392 packet-vector
pairs, and independent checks of 1418 coefficients passed. See the
[historical-direction and readout-direction report](explore_outputs/tgnn_mechanism_discovery/TGAT_CANCELLATION_GEOMETRY_REPORT.md).

## Minimal implemented pipeline

1. Strictly load Wikipedia, the TGAT checkpoint, and the QIEA recent-K sampler.
2. Change only the timestamp of the same real historical event so that it moves
   from rank K+1 to rank K.
3. Run two timing controls with the same displacement magnitude that do not
   cross the boundary.
4. Record logits, two-hop sampled occurrences/paths, and unique event sets.
5. Compute causal single-event deletion profiles for smoke cases. Deletion
   happens before Top-k truncation, allowing backfill from real history rather
   than leaving padding.

The intervention order is fixed: stable sorting by `(timestamp, event_id)` →
strict `timestamp < cutoff` → event deletion → recent `[-K:]` → left-aligned
padding. This matches the QIEA TGAT used by the frozen checkpoint.

## Running the code

The environment verified on the current machine is `TemGX` (CPU):

```bash
PYTHONPATH=src /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.cli --config configs/wikipedia.yaml
```

Structural regression tests without a pytest dependency:

```bash
/home/chenruizhang/.conda/envs/TemGX/bin/python tests/run_tests.py
```

Default output:

`explore_outputs/tgnn_mechanism_discovery/results/sampling_cliff_smoke.json`

## Current evidence levels

- TGAT behavior: confirmed in two frozen dataset/checkpoint settings, Wikipedia
  and Reddit. Full receptive-field, no-backfill, non-boundary, and matched-K
  checks are complete.
- TGAT mechanism: the lower historical packet, content–lag binding, and root
  historical query have activation-level localization and path-sufficiency
  support. No unique natural causal mechanism is claimed.
- Equifinality: the originally preregistered RBO prevalent-decoupling hypothesis
  was not supported. The NL1 version is a definition-sensitive minority
  phenotype.
- TGN: the prospective 80-case holdout passed both preregistered criteria,
  supporting Memory–Neighborhood Interference. Cross-dataset replication has
  not been completed.
- TGN sampling recomposition: the new 100-case matched replication showed a
  weaker signal and failed the original magnitude gate. It is reported
  separately from the memory-interference endpoint above. The entry point is
  `sampling_cliff.tgn_boundary`, with configuration
  `configs/tgn_wikipedia_boundary100.yaml`; 35/35 regression checks passed.
- TGAT path mechanism: exploratory path decomposition is complete for 100 cases
  per dataset; 38/38 regression checks passed at that stage. Mechanism readouts
  use the earlier joint-path 18-event non-boundary panel and are not mixed with
  full-panel behavior readouts.
- TGAT prediction: a prospective test used 200 entirely new contexts, full
  non-boundary/no-backfill panels, and the original timing controls. Historical
  message contrast is predictive, but additional explanatory value has not been
  established. Checks at that stage: 41/41.
- TGAT organization: safe retained-root-event panels in 151 matched cases show
  measurable responses to history rebinding, but magnitude/amplification gates
  failed. Magnitude increments and event-level vector modulation are reported
  separately. Checks at that stage: 45/45.
- TGAT direction: on 200 new contexts, local root + Key + Value approximations
  predict the direction of historical-path residuals and full changes.
  Preselected reversals succeeded in approximately 24% of cases, so reliable
  control is not established. Checks at that stage: 51/51.
- TGAT specificity: the new gate×clock control on the original 200 cases did
  not support a strong time×recursive-history-specific effect. Replacing the
  same event at a fixed time reproduced the main pattern. Pursuit of the
  stronger mechanism claim stopped; multipath effects under ordinary
  replacement are retained. Bounded-oracle capability is distinguished from
  prediction success. Checks at that stage: 58/58.
- TGAT exact cancellation: independent replication on 200 new queries confirmed
  cancellation between physical historical packets and context modulation,
  with unmasked baselines fixed and native interventions rechecked. The
  predefined overlap condition failed; its direction was not reversed to
  rescue the result. Activation hybrids, targeted panels, and the scope of the
  original checkpoints remain explicit. Checks at that stage: 67/67.
- TGAT signed-pair explainer: after pilots with 40 targets per dataset, the
  frozen six-event pair-deletion candidate underwent conditional validation on
  the disjoint remaining targets, 59/60 for Wikipedia and 60/60 for Reddit.
  Pair prediction and counterfactual pair-selection criteria passed; the
  factual-explanation criterion failed. The original full-60 protocol failed
  because one Wikipedia target had fewer than six historical events, so this
  does not establish full coverage or public-method SOTA performance. See the
  [pilot report](explore_outputs/tgnn_mechanism_discovery/TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md)
  and [holdout-validation report](explore_outputs/tgnn_mechanism_discovery/TGAT_SIGNED_PAIR_VALIDATION_REPORT.md).

Native explainer comparison infrastructure uses the authors' TGNNSHAP framework
as the primary host, with separate official entry points retained for TemGX,
CoDy, and TempME. See the
[running instructions](explore_outputs/tgnn_sota_comparison/native_framework/README.md).
Our method was evaluated through the native interface on 10 real temporal test
targets with fully trained weights, followed by independent replay.
**The earlier claim of beating the original methods/SOTA has been withdrawn.**
Deletion-based and retention-based fidelity were used to support an invalid
interpretation of superiority. Under the retention-based definition in the
TGNNSHAP paper, TGNNSHAP outperforms our method on the same 10 targets. A fresh
forward-pass check covered 3120 points across three methods and two perturbation
types. Historical values and files are retained. See the
[protocol audit and withdrawal notice](explore_outputs/tgnn_sota_comparison/runs/native_pilot10_protocol_audit/REPORT.md).

The 2026-10-13 historical closure is documented in
`explore_outputs/tgnn_mechanism_discovery/FINAL_CLOSURE_REPORT.md`, with an
independent audit in
`explore_outputs/tgnn_mechanism_discovery/FINAL_EVIDENCE_AUDIT.md`. The
machine-readable evidence matrix is
`explore_outputs/tgnn_mechanism_discovery/results/closure_summary.json`.

- TGAT controlled balance support: prospective recruitment with unchanged strict
  matching yields 31/46 matched queries. The exact nonlinear primary gate fails;
  separately frozen conditional affine readout-direction dependence passes on
  both datasets. See the
  [report](explore_outputs/tgnn_mechanism_discovery/TGAT_BALANCE_SUPPORT_REPORT.md).
- TGAT historical-response alignment: a frozen orthogonal activation test raises
  exact nonlinear strong-cancellation frequency by 26.9/29.4 percentage points
  on 67/34 defined Wikipedia/Reddit queries; the separate prospective prediction
  gate fails. This is conditional model-assisted computation, not a
  natural-history law. See the
  [report](explore_outputs/tgnn_mechanism_discovery/TGAT_HISTORY_COHERENCE_REPORT.md).
