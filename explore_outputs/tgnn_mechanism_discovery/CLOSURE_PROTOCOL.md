# Closure protocol: historical dependency recomposition

Frozen: 2026-10-13, before restarting the incomplete long-running experiments.

## Claim under evaluation

Primary phenomenon:

> A local top-k admission can systematically reorganize the marginal effects
> of retained historical events in a frozen TGAT, beyond the direct replacement
> of one root neighbor.

Mechanism candidate:

> The admitted candidate's lower historical packet, especially edge content,
> its lag binding, and valid-position support, mediates part of this
> reorganization together with the root historical query.

Secondary phenotype:

> Similar scalar predictions can be realized by different event-deletion
> response surfaces (historical equifinality).

The direct equifinality phenotype is frozen as both:

- absolute logit difference <= 0.1; and
- normalized-L1 deletion-profile distance >= 0.1.

These thresholds reuse the earlier strict decoupling diagnostic. Merely moving
a prediction closer to a reference state is called path restoration, not
equifinality. The prior 67/10/21/2 sign quadrants remain a restoration
diagnostic and must not be reported as equifinality prevalence.

Audit clarification (2026-10-13, after results): the closure analyzer also
reports a stricter, four-condition robustness count that adds same-sign logits,
non-degenerate profiles, and control-adjusted excess. That four-condition
version was not the definition frozen above and must not be presented as the
preregistered primary phenotype.

## Required evidence for closure

### C1. Within-dataset prevalence — already passed on Wikipedia

- Frozen hash-selected 100 cases.
- Fixed-window no-backfill diagnostic separates deletion from replacement.
- Candidate lower representation intervention has a median positive reduction
  with bootstrap interval above zero and at least 60/100 positive cases.
- Identity and reconstruction gates pass.

### C2. Independent dataset/model-checkpoint replication — required

- Frozen Reddit TGAT checkpoint and separately frozen hash-selected 100 cases.
- Apply exactly the same primary definition and no outcome-dependent filtering.
- Primary pass: full-subtree absolute dependency-distance reduction has median
  bootstrap 95% interval strictly above zero and at least 60/100 positive.
- Report lower edge, time, edge+time, edge+time+mask, and full packet regardless
  of the primary result.

### C3. Controlled content–lag isolation — required

- Equal-count, full-K Wikipedia cases only; report eligibility coverage.
- Edge x Time 2x2 on raw deletion effects.
- Joint token permutation must be invariant and edge permutation must equal
  inverse-time permutation. Report the count passing the original 2e-6
  tolerance. Following the documented pre-output numerical amendment, 1e-5 is
  the execution safety bound; behavioral distances must materially exceed it.
- A content–lag mechanism is supported only if mismatched bindings alter the
  deletion-response surface beyond the joint-permutation null in a majority of
  eligible cases. Effect distributions and signs must be reported; no p-value
  fishing or selected permutation reporting.

### C4. Path sufficiency and equifinality boundary — required

- Run candidate content, time, root query, and their joint patch on all 100
  frozen Wikipedia cases.
- Report prediction-restoration/dependency-restoration quadrants for every
  intervention.
- The prior 12 full-subtree dependency failures are a frozen diagnostic subset.
  Joint path is considered explanatory, not confirmatory, if at least 6/12
  become positive; all-case distributions remain primary.
- Historical equifinality remains a phenotype if output and response-surface
  restoration are weakly associated and the direct frozen phenotype is present
  prospectively on Reddit. It is not called universal from the restoration
  quadrants alone.

### C5. Robustness and failure boundary — required after C2–C4

- Stratify by source/destination root, original prediction-change magnitude,
  original dependency distance, valid-history support, and safe-panel size.
- Repeat the structural boundary experiment at K in {5, 20} on frozen
  structure-selected panels, using the same checkpoint and no retuning.
- Report whether the phenomenon changes smoothly with K or is concentrated at
  one sampling width. These are robustness diagnostics, not new primary tests.
- List strongest positive, null, and reversed cases with packet/support
  properties; do not discard failures.

## Model-family generalization

TGN chronological-memory replay is a separate estimand because TGAT sampling
state and TGN mutable memory are different mechanisms. It is included in this
campaign only if an auditable frozen TGN checkpoint plus deterministic replay
pipeline already exists. Otherwise the TGAT phenomenon can close at C1–C5,
with TGN explicitly registered as the next model-family study rather than
silently inferred.

## Decision rule

- **Confirmed for two frozen TGAT settings:** C1 and C2 pass, all validity gates
  pass, and C3 identifies a reproducible packet/binding mechanism.
- **Dataset-specific but real:** C1 passes and its gates hold, but C2 fails.
- **Behavior confirmed, mechanism unresolved:** C1/C2 pass but C3 or C4 fails.
- **Weakened to intervention artifact:** identity/null gates fail or fixed-window
  controls eliminate the effect.

All artifacts, commands, hashes, eligibility counts, failed runs, and null
results are retained in `explore_outputs/tgnn_mechanism_discovery/`.
