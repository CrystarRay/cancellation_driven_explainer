# Ours native v1: prospective adaptation and execution

2026-10-17. User explicitly requested running our explainer adjusted to the
selected native framework. No new candidate outcomes have been inspected.

Anchor: frozen signed-pair candidate; TGNNSHAP host commit
0d9bbb0236ac19cb3ba2541f6745f074d45ddf1d. Start with Wikipedia TGAT because
the mechanism implementation is two-layer TGAT-specific. Train the host's
Wikipedia model with its unchanged YAML settings and native training function
in an isolated output directory. No architecture conversion of old weights.

Candidate adaptation: collect baseline and single-event-deleted first-layer
outputs through the native two-layer model. Sum those local activation changes,
then recompute the native top attention, projector and prediction head with the
native masks. This preserves the prior local-response/nonlinear-readout idea.
All distinct non-padding events in the sampled computational graph are eligible;
the old six-event cap is removed. Native singleton and unmasked surrogate
identities must agree within 1e-5 before selecting any explanation.

Search: deterministic greedy expansion by one event using the interaction-aware
surrogate, producing a coalition for each size 1..N. Maximize absolute deletion
logit change, matching the preselected native fidelity_plus_logit metric.
This changes the former directional pair objective and is an explicit new
candidate variant, not a claim that the old pilot method is unchanged.
Use the existing 52 native evaluation budget points; primary point index20.
No observed joint-deletion scores enter selection. Full native evaluations are
performed only after coalitions are saved. No outcome-based hyperparameter
selection or swapping to a stronger checkpoint for explanation scores.

First stage: synthetic correctness/identity audit, then a locked pilot of ten
targets chosen by the author's select_test_edges with random.seed(42). Keep all
failures. Record candidate counts, identity errors, selected events, surrogate
scores, native fidelity and compute costs. Candidate-only result does not imply
superiority to any baseline. Use the completed native checkpoint when available;
any interim checkpoint execution must be explicitly labeled provisional.
The native training split is 70/15/15 while its explanation loader hardcodes
80/10/10. Audit pilot targets against actual training membership and disclose
any overlap; do not silently drop targets or call the native non-train selector
strict temporal test-only. Five-seed/full-baseline benchmark remains separate.
