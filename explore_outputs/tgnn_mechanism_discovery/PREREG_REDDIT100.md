# Preregistration: Reddit cross-dataset replication

Date frozen: 2026-10-13, before inspecting any Reddit intervention outcome.

## Question

Does the candidate-subtree mechanism observed on Wikipedia replicate on a
second trained TGAT model and event stream?

The proposed behavior is not merely that changing a top-k neighbor changes a
prediction.  The stronger claim under test is that admitting one root neighbor
changes the marginal influence of retained historical events, and that this
dependency reorganization is mediated by the admitted neighbor's lower-layer
historical packet.

## Frozen assets and selection

- Dataset/model: Reddit, frozen two-layer TGAT checkpoint.
- Root history width: K=10.
- Structural cases: 100 context-node-diverse boundary probes selected only by
  SHA-256 priority from the final 15% of events.
- Selection uses no logits, labels beyond positive target eligibility,
  attributions, or intervention outcomes.
- The generated selection manifest and all four asset SHA-256 hashes are part
  of the result record.
- All model parameters remain frozen; vendor code is not modified.

## Primary replication test

For every retained, non-boundary panel event, compare its fixed-window deletion
effect immediately outside versus immediately inside a top-k admission boundary.
Patch the admitted candidate's full lower-layer subtree inputs in the inside
condition with the displaced candidate's outside inputs.

Primary outcome:

- per-case reduction in normalized-L1 dependency-profile distance after the
  full-subtree patch.

Primary success gate:

- the bootstrap 95% confidence interval for the median absolute distance
  reduction is strictly above zero, and
- at least 60 of 100 cases have positive reduction.

This gate is intentionally weaker than the Wikipedia point estimate and was
fixed before seeing Reddit outcomes.

## Component localization

Run these lower-layer patches on the same 100 cases:

1. lower edge features only;
2. lower time encodings only;
3. lower edge features plus time encodings;
4. lower edge features plus time encodings plus mask;
5. full subtree inputs.

The component analysis is confirmatory for direction but exploratory for effect
size.  We will report medians, bootstrap confidence intervals, and positive-case
counts for every component, including null or reversed results.

## Mandatory validity gates

- strict checkpoint loading;
- repeated frozen inference exactly deterministic;
- trace path equals ordinary inference within 1e-6;
- self-patch identity within 1e-6;
- full lower-subtree patch reproduces the existing top-layer representation
  patch within 1e-6;
- no model retraining or outcome-dependent case replacement;
- checkpoint and vendored source hashes remain unchanged.

## Interpretation boundaries

- Reddit node features, like Wikipedia node features, are all zero.  This is a
  cross-dataset/model replication, not a test of nonzero node-feature mediation.
- Hybrid activation patches are mechanism-localization diagnostics, not natural
  chronological histories.
- Normalized-L1 component effects do not identify factorial interaction.
- Failure of the primary gate falsifies broad cross-dataset generality under
  this checkpoint and selection; it will not be hidden by post-hoc filtering.
