# Preregistration: matched-target K robustness

Frozen before inspecting matched-target outcomes: 2026-10-13.

## Question

Does sampling-gated historical dependency recomposition persist or change
smoothly when the same target query and root side are evaluated at K in
{5, 10, 20}?

## Selection

- A unit is `(target_event_id, root_side)` on Wikipedia's test frame.
- It is eligible only when the structural boundary probe is admissible at all
  three K values. The candidate/displaced boundary pair may differ by K.
- Priority is SHA256 of `seed:dataset:target_event_id:root_side`; K and all
  model outcomes are excluded.
- Retain the smallest-hash tuple per context node, then the first 100 contexts.
- No outcome-dependent filtering or replacement is allowed.

## Intervention and common measurement panel

At each K, run the natural four retiming conditions: outside control,
crossing outside, crossing inside, and inside control. Construct that K's
top-20 deletion panel from the union of the four receptive-field traces, with
the K-specific candidate and displaced event required. Every K is then
measured on the identical stable union of the three K-specific panels (at most
60 events), using filter-before-recent-K deletion with backfill.

## Frozen outcomes

For each K:

- crossing normalized-L1 deletion-profile distance;
- maximum of the two continuous-control distances;
- dependency excess = crossing minus maximum control;
- case gate = dependency excess >= 0.1.

Report paired dependency-excess differences for K10-K5, K20-K10, and K20-K5,
plus all pass/fail transition patterns. No K is designated as a new primary
hypothesis test; these are robustness and failure-boundary diagnostics.

## Validity gates

- Frozen checkpoint and assets are identical across K.
- A no-op overlay must preserve logit within 1e-6 and exactly preserve the
  traced receptive field at every K.
- Each deletion-profile baseline must match its natural-condition logit within
  1e-6.
- Frozen manifest probes must recompute exactly before execution.
- Null and reversed cases remain in all summaries.

## Interpretation

A decreasing excess with K supports dilution or redundancy, not disappearance
of the mechanism. A non-monotone result motivates support/packet stratification.
Failure at all K weakens generality for this matched population. This experiment
does not by itself establish another model family or dataset.
