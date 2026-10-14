# Preregistration: prediction restoration versus dependency restoration

Date frozen: 2026-10-13, before running the 100-case joint root-path patch.

## Observation motivating the follow-up

The already completed Wikipedia full-subtree experiment contains four possible
recovery outcomes: prediction and dependency profile both move toward the
outside state, prediction only, dependency only, or neither.  The observed
weak association between these two recovery measures motivates, but does not
prove, a mechanism-level equifinality hypothesis.

## Hypothesis

A TGAT prediction can be restored through a different internal historical
dependency structure.  Candidate-subtree state and the root query provide
partly compensating paths, so matching the scalar output is not sufficient to
restore the event-deletion response surface.

## Frozen follow-up

- Dataset/checkpoint/cases: the existing frozen Wikipedia Batch-100 panel.
- Deletion semantics: mask after recent-k, without backfill.
- Run the existing top-layer component intervention on all 100 cases for:
  candidate content; root query; content plus time; and candidate content plus
  time plus root query.
- No case selection based on these new outcomes.

## Primary outcomes

For each patch, report separately:

1. reduction in absolute distance between patched and outside logits;
2. reduction in normalized-L1 distance between patched and outside deletion
   profiles;
3. the four sign quadrants of prediction restoration and dependency
   restoration;
4. Spearman association between the two continuous reductions.

The key falsifiable expectation is that the joint candidate+time+root-query
patch improves dependency restoration over candidate content alone in a
substantial fraction of the candidate-only failure cases.  We define
"substantial" in advance as at least 6 of the 12 already identified negative
full-subtree cases.  This threshold is descriptive because the 12 cases were
identified in prior data; the Reddit replication remains the out-of-dataset
test.

## Interpretation boundary

The scalar prediction is one-dimensional, so output matching can occur by
coincidence.  We will call the result mechanism-level equifinality only if the
disagreement is systematic across interventions/cases and survives fixed,
deterministic deletion profiles.  This experiment does not establish that one
path is the unique natural causal state.
