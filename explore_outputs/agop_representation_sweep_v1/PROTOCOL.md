# Frozen representation sweep — 2026-11-04

Current research: popular-fish plus native frozen TGN at old-camel commit
6e411f16024d6a9c6bcf32188f6cf5de0239718b, checkpoint SHA-256
1227f396bc621a2d41f590c00b1a7b5578bcc5fdc6ac7a49dadbd2008160c5ef.
User authorizes several useful AGOP candidates and meaningfulness evaluation.
No training, no architecture modification, no RFM iteration.

## Fixed scope and budget

Wikipedia, same native graph-sum TGN and strict retained-history replay as
agop_event_gate_prelogit_v1. Each cutoff's first two previous cases form dev
(six already inspected). The next six form validation (18 not in the previous
gate experiment, but reused in earlier memory studies; NOT pristine holdout).
Use the identical eight-candidate rule and keep-three objective. No dropping
cases by prediction, relevance, or outcome. Up to 24*256 native histories plus
four repeat audits per case, CPU single-thread, expected <10 minutes; stop and
report if execution exceeds 20 minutes. Source and case selection locked first.

## Meaning of representation

Primary: absolute difference from the full-history target probability after
selecting three events. Secondary: Spearman agreement between predicted set
scores and real probability errors, oracle regret, true representation-distance
agreement, context-bootstrap selection stability, matrix rank/effective rank.
This tests prediction-relevant event geometry, NOT transfer learning, semantic
node embeddings, task accuracy, or global representation quality.

All input coordinates are eight event-retention gates. For each representation
phi, F(a)=E_b[phi(native_replay(b))], b_i independently Bernoulli(a_i).
Nonlinear transforms occur BEFORE the expectation. Binary gates exactly delete
events from memory replay AND neighborhood lookup. The output at a vertex is
native; its derivative is a paired present/absent contrast, not GRU autograd.
All contexts: all eight events plus eight leave-one-out contexts. These exact
vertex Jacobians require 37 masks with six to eight retained events. No keep3
outcome is available during fitting. Every method scores all 56 keep3 sets by
mean_c ||F(c)-phi(full-history)+J_c(s-c)||^2, retaining offsets and cross terms.

## Twelve predeclared candidates

1. memory_pair: concatenated target endpoint effective memories, 344D.
2. embedding_pair: endpoint graph-sum embeddings, 344D.
3. preactivation: decoder fc1 output before ReLU, 172D.
4. prelogit: decoder ReLU output, 172D; previous anchor.
5. unit_prelogit: per-output L2 normalized prelogit, epsilon 1e-12.
6. standardized_prelogit: divide dimensions by calibration standard deviations,
   floored at 0.1*RMS of those deviations (minimum 1e-12); no outcome fitting.
7. head_components: elementwise final decoder weight times prelogit, 172D.
8. logit: native scalar decoder output.
9. probability: native scalar sigmoid output; previous stronger comparator.
10. hellinger: 2*(sqrt(p),sqrt(1-p)), 2D; Euclidean distribution geometry.
11. fisher_logit: logit Jacobian with context metric p_c*(1-p_c); a weighted
    pullback, distinct from the AGOP of expected Hellinger coordinates.
12. head_mix: [logit, sqrt(0.1)*||w||/sqrt(172)*prelogit], 173D; adds a fixed
    isotropic representation term to the prediction direction, no tuning.

Pre-execution priorities: logit/probability/Hellinger/Fisher and head-aware
metrics have strongest task alignment; raw layers and normalizations diagnose
where alignment is lost. All reuse the same 37 histories; low patch/dependency
cost. No claimed novel transplant. Exact head pullback J_r^T w w^T J_r equals
logit AGOP and is audited, not counted as a thirteenth independent candidate.
Two scoring ablations remove cross terms for logit and probability.

Controls: recency; existing native LRP restricted to the same candidates with
its original signed contributions and KL subset score. Report exact uniform
random-set mean and exact expected best of 8 and 45 distinct random sets,
computed with order statistics (no favorable seed). 45 matches 37 setup + 8
correction calls. Oracle over all 56 is retrospective only.

## Selection and evaluation separation

For each split lock all method scores, initial choices, and seven best one-swap
alternatives BEFORE reading keep3 native outcomes. Choose minimum probability
error among these eight as one replay correction; no matrix refitting.
Rank 12 representations on dev primary mean error, tie alphabetically, and lock
the chosen winner before validation fitting/evaluation. Report ALL validation
methods; distinguish the dev-selected primary from a posthoc validation winner.
Use no validation-driven hyperparameters or reruns. Bootstrap context stability
uses 32 fixed-seed resamples of the nine contexts, without outcome access.

Prespecified mechanistic audits: exact scalar-logit/head-pullback identity;
orthogonal coordinate invariance; decoder-nullspace vs decoder-direction
perturbations of equal norm. These last perturbations are algebraic probes of
the head, not reachable histories. Report real event-pair cancellation examples
as illustrative posthoc diagnostics, never as training or selection evidence.

## Evidence and sources

Evaluation source: prior gate run.py and original MemExplainer native.py/model.
Frozen external reference: MemExplainer https://arxiv.org/abs/2607.07716;
no published-score reproduction or SOTA claim. AGOP/RFM definition:
https://arxiv.org/abs/2212.13881 and https://arxiv.org/abs/2401.04553.
Hellinger geometry reference: https://pmc.ncbi.nlm.nih.gov/articles/PMC9954804/.
The concrete gate extension and candidate metrics are explicit constructions;
RFM results do not guarantee improvement under this discrete selection task.
