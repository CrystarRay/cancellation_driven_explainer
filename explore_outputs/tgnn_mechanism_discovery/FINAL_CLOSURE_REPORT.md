# TGNN mechanism-discovery final closure report

Date: 2026-10-13. This report closes the registered diagnostic campaign. Raw
case-level evidence is in `results/closure_summary.json`; the independent audit
is in `FINAL_EVIDENCE_AUDIT.md`.

## Decisions

| Question | Decision | Scope |
|---|---|---|
| Does a recent-K boundary crossing reorganize TGAT's use of retained history? | **Confirmed in two frozen TGAT dataset/checkpoint settings.** | Structurally admissible observed-event queries on Wikipedia and Reddit, one checkpoint each. |
| What computation carries the change? | **Activation-level mechanism supported.** | The admitted neighbor's lower historical edge/content–lag/valid-slot packet, jointly with the root historical query, is a sufficient restoration path. This does not prove a unique natural mediator. |
| Is prediction–dependency decoupling the main phenomenon? | **No.** | The preregistered RBO-based prevalent-decoupling gate failed (Wikipedia 1/100, Reddit 0/100). NL1 historical equifinality is a reproducible but definition-sensitive minority phenotype. |
| Does TGN memory generally compensate for neighborhood deletion? | **No universal compensation law.** | The supported phenomenon is **Memory–Neighborhood Interference**: mutable memory can compensate, amplify, reverse, or create an effect absent under Frozen Memory. |

## Main TGAT behavior

The final name is **Sampling-Gated Historical Dependency Recomposition**:

> Moving one event across a recent-K root boundary changes the deterministic
> single-event deletion-response surface of other retained historical events,
> beyond equal-amplitude retiming controls.

The primary dependency-excess medians were 0.217 on Wikipedia and 0.279 on
Reddit using the original top-20 panel; all 100 cases were positive in each
dataset. With every unique event in the four-condition trace union, the medians
were 0.184 and 0.237, again 100/100 positive. Thus the result is not a top-20
readout artifact.

The mask-after-Top-k control forbids deletion backfill. Its non-boundary excess
median remained 0.134 on Wikipedia and 0.150 on Reddit, with 100/100 positive in
both settings. Thus the behavior is not explained by the displaced boundary
event or by deletion-induced backfill alone.

## Mechanism evidence

- Full lower-packet transplantation reduced dependency distance with median
  0.066 on Wikipedia (88/100 positive) and 0.054 on Reddit (86/100 positive).
- On the first 20 full receptive-field cases, the same reduction was 0.041
  (19/20) on Wikipedia and 0.066 (16/20) on Reddit; both bootstrap intervals
  were above zero.
- Edge-only effects were stable on both datasets; encoded-time-only effects
  were null in aggregate. Edge+time and edge+time+valid-mask were stronger.
- Breaking content–lag binding changed the deletion surface in all 66 eligible
  Wikipedia cases and 98/100 Reddit cases, far above the amended 1e-5 numerical
  safety bound. One case per dataset missed the original 2e-6 aggregate gate;
  this amendment is retained and must be disclosed.
- Joint candidate-packet plus root-query patching reduced dependency distance
  by median 0.121 on Wikipedia and 0.147 on Reddit, with 99/100 positive in
  each. It rescued 11/12 frozen Wikipedia packet-only failures. Continuous
  prediction/dependency restoration Spearman correlations were 0.310 and
  0.549, respectively.

These are hybrid activation interventions. They establish localization and
path sufficiency, not that the patched state is naturally reachable, minimal,
or unique.

## K robustness and failure boundary

The matched experiment held target, root side, selection rule, and readout
coordinates fixed across K=5,10,20. Median dependency excess was
0.283/0.197/0.176 and the 0.1 gate passed in 87/72/69 cases. K=10 minus K=5 had
median -0.056 (bootstrap interval [-0.124,-0.003]); K=20 minus K=5 had median
-0.101 ([-0.178,-0.044]). Only 43/100 passed at all three K values, showing
substantial non-monotone case heterogeneity.

The exact boundary candidate/displaced pair can differ by K. Therefore this is
robustness evidence for persistence with average dilution, not a pure causal
estimate of changing K.

## Equifinality boundary

Three quantities remain separate:

1. The preregistered RBO-based common-decoupling hypothesis failed.
2. The 67/10/21/2 restoration quadrants describe hybrid patch behavior and are
   not prevalence estimates.
3. The protocol's two-condition natural NL1 phenotype occurred in 21/100 and
   16/100 top-20 cases on Wikipedia and Reddit; on full panels it occurred in
   24/100 and 16/100. A post-result, control-adjusted four-condition robustness
   count was 16/100 and 12/100 on top-20 panels, and 21/100 and 15/100 on full
   panels. The four-condition count is not presented as preregistered.

The defensible conclusion is a reproducible minority phenotype worth a new,
clean preregistration—not confirmation of broad explanation–prediction
decoupling.

## TGN prospective result

The Batch-20 discovery split suggested multiple regimes. The frozen ranks
21–100 then served as the prospective holdout. On those 80 cases:

- 76/80 had absolute Memory Replay increment above 0.01;
- median absolute increment was 0.165, bootstrap 95% interval [0.134,0.222];
- 26 were compensation, 37 amplification, 12 direction reversal, and 5
  neighborhood-null;
- both the preregistered magnitude/prevalence gate and heterogeneous-regime
  gate passed; all identity errors were zero.

This supports **Memory–Neighborhood Interference** for the frozen TGN
Wikipedia replay estimand. It does not yet establish cross-dataset or
cross-checkpoint generality, and the zero-memory replay is not a reconstruction
of training-time memory.

## Validity and reproducibility

- All required artifacts are present in `results/closure_summary.json`;
  `missing_artifacts` is empty.
- All model/trace/profile identity and reconstruction gates passed, except the
  disclosed controlled-experiment tolerance amendment above.
- The final structural regression suite passes 32/32 tests.
- Assets, checkpoints, manifests, failed/cancelled runs, and Slurm commands are
  retained. The repository currently has no Git HEAD and the working tree is
  untracked; this is the remaining reproducibility risk before circulation.

## Recommended paper-level framing

The strongest paper direction is the TGAT behavior plus mechanism chain:
**Sampling-Gated Historical Dependency Recomposition: How Local Temporal
Neighbor Admission Rewrites a TGNN's Use of Retained History.** TGN
Memory–Neighborhood Interference is now a prospectively supported second
mechanism family, but should remain a separate study until independently
replicated.
