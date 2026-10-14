# Independent evidence audit: TGNN mechanism-discovery closure

Audit date: 2026-10-13. This document audits the preregistrations, raw JSON
artifacts, human-readable reports, and the corresponding implementations under
`src/sampling_cliff/`. It does not modify experiment code or results.

## Executive decision

The evidence supports a real and reproducible **TGAT sampling-gated historical
dependency recomposition behavior** in the two frozen settings tested
(Wikipedia TGAT and Reddit TGAT). The strongest defensible statement is:

> In structurally admissible observed-event queries, moving one historical
> event across a recent-K root boundary changes not only the admitted root
> neighbor but also the deterministic single-event deletion-response surface
> of retained history. The effect survives continuous retiming controls,
> removal of the boundary pair from the readout, full receptive-field panels,
> and no-backfill fixed-window diagnostics on both Wikipedia and Reddit.

The evidence also supports a narrower **activation-level mechanism
localization**: the admitted neighbor's lower historical packet, particularly
historical edge content and content-lag/valid-slot organization, mediates part
of the recomposition, together with the root's lower-layer historical query.
This is sufficient-path evidence, not proof that these are unique natural
causal mediators.

The campaign does **not** confirm the originally preregistered broad
prediction-explanation decoupling claim. A later NL1-based historical
equifinality phenotype appears as a minority regime, but its definition has a
documented protocol inconsistency and must be reported separately from the
failed RBO-based decoupling gate.

TGN memory-neighborhood interference is a separate phenomenon and now passes
its preregistered prospective 80-case holdout gates. This confirms material,
heterogeneous interference in the frozen Wikipedia TGN replay estimand; it
does not make the TGAT boundary mechanism and TGN mutable-memory mechanism the
same phenomenon.

## Evidence matrix

| Claim | Frozen evidence | Main result | Audit status |
|---|---|---|---|
| TGAT boundary crossing reorganizes historical deletion effects on Wikipedia | Hash-selected, context-diverse 100; K=10; equal-amplitude controls | top-20-panel dependency excess median 0.2172, CI [0.1670, 0.2855], 100/100 positive | Passed |
| Same behavior on Reddit checkpoint/data | Separately frozen 100; same TGAT protocol | top-20 median 0.2785, CI [0.2180, 0.3791], 100/100 positive | Passed; second setting, not broad model-family generality |
| Top-20 panel did not create the behavior | All unique events in four-condition trace union | Wikipedia median 0.1838, 100/100 positive; Reddit median 0.2373, 100/100 positive | Passed |
| Effect is not only deletion-induced backfill | Mask-after-Top-k, no-backfill full-panel diagnostic | Wikipedia non-boundary median 0.1344, CI [0.1162, 0.1461], 100/100 positive; Reddit 0.1500, CI [0.1280, 0.1710], 100/100 | Passed in both frozen settings |
| Behavior persists across K | Same target/root admissible at K=5/10/20; common union panel | medians 0.2834/0.1973/0.1763; gate counts 87/72/69; all identity gates pass | Passed as robustness; overall attenuation with substantial case-level heterogeneity |
| Candidate lower historical representation mediates recomposition | Fixed-window activation transplant, 100 cases; full-panel first-20 check | Wikipedia median reduction 0.0660, 88/100 positive; Reddit 0.0539, 86/100. On Reddit's full receptive-field panel, full-packet reduction is 0.0660, CI [0.0490, 0.1036], 16/20 positive | Passed in both frozen settings and survives the Reddit full-panel check |
| Lower packet is carried mainly by edge/history support rather than time alone | Lower-call component patches | Wikipedia edge 0.0234 (71/100), time -0.0010 (46/100), edge+time 0.0436 (75/100), full 0.0660 (88/100); Reddit edge 0.0333 (82/100), time 0.0023 with CI crossing 0, edge+time 0.0528 (84/100), full 0.0539 (86/100) | Supported; time-only null is not evidence that time never matters |
| Content-lag binding matters | Equal-count/full-K 2x2 and three permutation falsifications | Wikipedia eligible 66/100; all 66 exceed 1e-5 for each mismatch. Reddit eligible 100/100; 98/100 exceed 1e-5 for each mismatch. Joint permutations remain numerical nulls | Passed as an off-manifold activation diagnostic |
| Candidate packet plus root query is a sufficient restoration path | Joint top-layer patch, fixed-window profiles | joint reduction median 0.1207, 99/100 positive on Wikipedia; 0.1465, 99/100 on Reddit; 11/12 frozen Wikipedia subtree failures rescued | Strong sufficiency evidence; not uniqueness or full recursive mediation |
| Original prediction-dependency decoupling is common | Preregistered RBO/excess definition | Wikipedia 1/100; Reddit 0/100 | Rejected as a prevalent primary phenomenon |
| Direct historical equifinality is a minority regime | Later NL1-based threshold | top-20 control-adjusted count: Wikipedia 16/100, Reddit 12/100; full-panel: Wikipedia 21/100, Reddit 15/100 | Candidate minority phenotype; definition provenance must be repaired before confirmatory use |
| TGN memory and sampled-neighborhood paths interfere | Frozen-final-weight, zero-memory chronological replay; discovery 20 plus prospective holdout 80 | Holdout: 76/80 absolute increments >0.01; median absolute increment 0.1648, CI [0.1340, 0.2218]; 37 amplification, 26 compensation, 12 reversal, 5 neighborhood-null; identity error 0 | Both preregistered holdout gates passed |

All quoted intervals are fixed-seed target-level bootstrap intervals from the
artifacts. They are useful uncertainty summaries for the frozen samples, not
automatic iid population-confidence guarantees for a temporally dependent
event stream.

## Matched-K audit

The full matched run is valid and materially improves the earlier independent
K-specific comparison:

- 3,358 `(target, root_side)` tuples were structurally admissible at all three
  K values; context deduplication left 508, and 100 were frozen by an
  outcome- and K-independent SHA256 priority.
- All 100 frozen tuples executed. No-op logits and traces match exactly for
  K=5, 10, and 20; all profile baselines satisfy the numerical identity gate.
- The shared readout is the stable union of the three K-specific top-20 panels,
  at most 60 events, so each K is evaluated over the same event-ID coordinates.
- Median paired differences are K10-K5 = -0.0562, CI
  [-0.1239, -0.0035], and K20-K5 = -0.1008, CI
  [-0.1779, -0.0442]. K20-K10 is -0.0087 with an interval crossing zero.
- Only 43/100 pass the 0.1 case gate at all three K. There are 22
  pass-pass-fail, 15 pass-fail-pass, 7 pass-fail-fail, 7 fail-pass-pass, 4
  fail-fail-pass, and 2 fail at all three K.

Therefore the warranted interpretation is **persistence with average dilution
as K grows, plus strong non-monotone case heterogeneity**. It is too strong to
claim a deterministic monotone K law.

There is also a design boundary: the candidate/displaced boundary pair is
allowed to differ with K. The study holds target and root side fixed, but it
does not hold the exact historical perturbation fixed. Paired K differences
therefore combine the effect of K with the K-specific boundary event and
subtree it admits. The run is a good robustness/failure-boundary diagnostic,
not a clean causal estimate of changing K alone.

## Behavior audit

The core behavior has unusually strong internal validity for a diagnostic
study:

- case selection is structural and outcome-blind;
- the treatment and two controls retime the same event by equal float32 time
  increments;
- controls preserve sampled membership/path, whereas crossing produces the
  intended one-for-one root swap;
- deterministic logits, trace identities, and profile baselines pass;
- the effect survives excluding retimed/displaced events;
- the effect survives replacing top-20 panels with the full trace-union event
  set in both datasets;
- in both datasets, it survives a fixed-window deletion that forbids
  historical backfill. Reddit's full-panel non-boundary excess is 0.1500 with
  100/100 cases positive, closely matching the Wikipedia conclusion.

The strongest current scientific label is therefore
**sampling-gated historical dependency recomposition**, not merely “sampling
has an effect.” The experiment measures how a local admission changes the
marginal response to deleting other historical events.

The scope must remain explicit. These are structurally admissible,
context-diverse observed-event queries under one TGAT implementation, one
checkpoint per dataset, zero node features, two layers, and recent-neighbor
sampling. They are not random samples of all queries, do not cover negative
link queries, and do not establish prevalence over all TGNNs.

## Mechanism audit

The mediation evidence forms a coherent chain:

1. A top-layer candidate representation transplant moves the inside deletion
   profile toward the outside state in both datasets.
2. Lower-call reconstruction shows that edge/time/mask inputs reproduce the
   candidate representation effect when node features are all zero.
3. Edge-only effects are stable; encoded-time-only effects are null in
   aggregate; edge+time and full packets are stronger.
4. Joint token permutations are invariant, while breaking edge-time pairing
   changes the response surface far beyond numerical noise.
5. Adding the root historical query to the candidate packet nearly restores
   the outside deletion profile in almost every case.
6. The packet mediation is not confined to the original top-20 readout. On the
   first 20 frozen Reddit cases with complete trace-union panels, the full
   subtree packet reduces dependency distance by a median 0.0660 (bootstrap
   interval [0.0490, 0.1036]) and is positive in 16/20 cases; all identity
   gates pass.

This supports the statement that **candidate historical packet composition and
its compatibility with the root historical state are sufficient channels for
much of the observed recomposition**.

Three limits matter:

- The patches create hybrid activations and do not replay natural histories.
  They localize a model computation but do not establish the frequency of the
  same mediator under naturally occurring stream changes.
- The reported factorial `l1_magnitude` is nonnegative by construction. It
  demonstrates non-additive raw-event effects but cannot by itself establish
  the sign of synergy or antagonism. Across all event rows, signed
  interactions are mixed and should not be summarized as uniformly positive
  interaction.
- The joint candidate+time+root-query patch covers a large fraction of the
  changed top-layer input state. Its near-complete restoration is evidence of
  sufficiency, but not evidence that the path is minimal, unique, or the only
  natural cause.

The controlled numerical amendment is transparent but should be carried into
every final report. The original text contains both a 1e-6 joint-permutation
statement and a 2e-6 required-gate statement. One Wikipedia and one Reddit case
miss the later 2e-6 aggregate identity criterion, while every case passes the
amended 1e-5 execution bound. Observed binding distances are roughly 1e-2,
thousands of times larger than the numerical discrepancies, so the scientific
signal is not plausibly numerical noise; nevertheless this is an amended, not
pristine, confirmatory gate.

## Equifinality audit

Three measurements must not be merged:

1. **Preregistered RBO decoupling.** Requires stable prediction plus a large
   RBO ranking switch and control excess. It failed: 1/100 on Wikipedia and
   0/100 on Reddit.
2. **Path-restoration quadrants.** Counts whether a hybrid patch moves the
   scalar prediction and deletion profile closer to the outside state. The
   67/10/21/2 Wikipedia split is useful mechanism evidence, but is not direct
   equifinality prevalence.
3. **Natural NL1 equifinality.** Counts a small crossing logit difference and a
   materially changed deletion-response surface. This is a later phenotype and
   appears in a minority of cases.

There is a protocol inconsistency in the third item. `CLOSURE_PROTOCOL.md`
defines the direct phenotype using two conditions: absolute logit change at
most 0.1 and crossing NL1 at least 0.1. `closure_analysis.py` calls a stricter
four-part definition “strict_frozen”: it additionally requires same-sign
logits, both profile L1 norms at least 1e-3, and **control-adjusted excess** at
least 0.1. The analyzer does retain the two-condition count as a sensitivity
analysis, but the local preregistration does not establish that the four-part
version was frozen in advance.

Accordingly, the defensible reporting is:

- two-condition top-20 sensitivity: Wikipedia 21/100, Reddit 16/100;
- four-condition control-adjusted robustness count: Wikipedia 16/100, Reddit
  12/100;
- full-panel two-condition sensitivity: Wikipedia 24/100, Reddit 16/100;
- full-panel four-condition robustness count: Wikipedia 21/100, Reddit 15/100.

These results support “a reproducible minority phenotype worth targeted
study,” not “the originally preregistered decoupling phenomenon was confirmed.”
Before a paper-level confirmatory claim, freeze one name and one definition,
calibrate the 0.1 logit tolerance to prediction/probability scale, and test it
on untouched checkpoints or datasets.

The joint-path preregistration also required Spearman associations between
continuous prediction and dependency restoration. They are computable from
the raw cases but absent from the JSON summary and closure report. Independent
recalculation gives, for the joint patch, approximately 0.310 on Wikipedia and
0.549 on Reddit. This is another reason not to describe restoration as
universally decoupled.

## TGN interference audit

The TGN experiment is conceptually separate from TGAT sampling recomposition.
Its estimand uses final frozen weights, all-zero memory initialization, original
event-ID batches of 200, and chronological replay. It intentionally does not
reconstruct checkpoint training-time memory.

The 20-case discovery pilot established that Frozen Memory deletion and
chronological deletion can disagree materially and in both directions. It did
not establish that “memory compensates” generally: compensation was 10/20,
amplification 6/20, direction reversal 2/20, and neighborhood-null 2/20. This
motivated the more faithful name **memory-neighborhood interference**.

The preregistered prospective decision uses only ranks 21-100 of the frozen
manifest. On these untouched 80 holdout cases:

- 76/80 have an absolute Memory Replay increment above 0.01, exceeding the
  60/80 prevalence threshold;
- the median absolute increment is 0.1648 with bootstrap interval
  [0.1340, 0.2218], whose lower bound exceeds the frozen 0.05 threshold;
- classifications are 37 amplification, 26 compensation, 12 direction
  reversal, and 5 neighborhood-null, so compensation and amplification each
  comfortably exceed the frozen 10% heterogeneity threshold;
- all identity errors remain zero.

Both prospective gates therefore pass. Within this frozen-final-weight,
zero-memory Wikipedia replay estimand, material and heterogeneous
memory-neighborhood interference is confirmed rather than merely a discovery
candidate. “Memory Compensation” remains only one regime, and the result does
not reconstruct training-time checkpoint memory or establish prevalence on a
second TGN dataset/checkpoint.

## Reproducibility and reporting risks

1. **No repository commit exists.** `git rev-parse HEAD` fails and the entire
   working tree is untracked. Asset hashes and upstream vendor hashes are
   recorded, but the experiment implementation/config state is not pinned by a
   local commit. This is the largest reproducibility gap and should be fixed
   before external circulation without rewriting the retained run artifacts.
2. Most raw results record asset hashes and config paths, but not hashes of the
   config, experiment source, or full environment lock. A mutable absolute
   config path is weaker than a content hash.
3. `README.md`, `COMPARABILITY_REPORT.md`, `SCIENTIFIC_CHANGELOG.md`, and the
   matched-K human report lag the completed raw artifacts. In particular, the
   README still says Reddit, K robustness, and mechanism ablations are not
   complete.
4. The raw closure artifact set is now complete, including Reddit fixed-window,
   Reddit full-panel first-20 subtree mediation, and TGN Batch-100. Any closure
   summary generated before those files landed is stale and must not be used
   for the final claim table.
5. Bootstrap and Wilson intervals should remain target-level descriptive
   uncertainty summaries. Context deduplication reduces obvious dependence but
   does not make temporally related targets iid.
6. Cross-dataset replication uses two datasets/checkpoints but the same TGAT
   family and code path, and both node-feature matrices are zero. Claims about
   other samplers, architectures, nonzero node features, seeds, or model
   families remain open.
7. “Full panel” means all unique events in the four baseline trace unions. It
   does not mean every event that could newly appear after every deletion and
   backfill operation. The label is appropriate as receptive-field coverage,
   but should not be expanded to an unrestricted entire-history explanation.

## Final claim language recommended by the audit

**Behavior:** confirmed in two frozen TGAT dataset/checkpoint settings under
the registered admissible-boundary estimand.

**Mechanism:** supported at activation level: the admitted neighbor's lower
historical packet and its compatibility with the root historical query mediate
a substantial part of recomposition. Natural-history uniqueness and broad
architecture generality remain unresolved.

**Equifinality:** supported only as a definition-sensitive minority phenotype;
the original prevalent RBO decoupling hypothesis was rejected.

**TGN:** material, heterogeneous memory-neighborhood interference is confirmed
for the frozen Wikipedia zero-memory replay estimand by the preregistered
80-case holdout. Cross-dataset/checkpoint generality and training-time-memory
counterfactuals remain open.
