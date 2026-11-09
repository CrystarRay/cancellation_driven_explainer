# Iterative AGOP in the native MemExplainer link-explanation protocol

Frozen before new comparison outcomes, 2026-11-08; work stays on main.

Use the existing checkpoint trained by the original MemExplainer training
script. Use the original Wikipedia explanation data loader, its train-data
neighbor finder, 100 warm-up batches of 100 events, float64 graph-sum TGN,
depth-5 memory backtracking, all children, tracing from batch zero. Explain
the first 20 consecutive targets after warm-up, with no outcome filtering.
These are the original script's training-prefix explanation targets, not
held-out model-test examples. They differ from the previous 18-case pilot.
The published local config allows 500 targets; 20 is a bounded pilot.

Run the original per-target attribution body unchanged. Use all nonpadding
contributed events as the common pool, no eight-event restriction. AGOP receives
the event IDs but never contribution values. Set the supported given-number
budget to three (or all events if fewer exist). Report pool sizes and actual
retained counts. Native candidate support is shared rather than independently
discovered by AGOP; account for the shared native setup cost separately.

The native script resets memory and replays only selected historical events,
retaining the original train-data neighbor finder throughout. Selected events
in the target batch join the query batch but cannot affect its pre-update
memory. Do not filter neighborhoods or move target-batch events into warm-up.
Run its literal selected-history evaluation body for every final method output
and qualify the faster feature-capture path against it. Record both its
Bernoulli KL and absolute positive-probability difference.

MOSEK/cvxpy are unavailable. Replace only the integer subset solver with
exhaustive enumeration of every keep3 subset under the identical signed-logit
Bernoulli KL objective. Save objective values and selections. This is an exact
optimizer substitution, not an unchanged full-script reproduction. Ties use
lexicographic event order. Native LRP/backtracking/normalization are unchanged.
Reuse the previously qualified memoization of unchanged pending-message
attributions during warm-up; compare a traced batch with original full forward.

AGOP: logit wrt pre-encoder features, full empirical metric in the exact1720D
sum coordinates of the11008D native feature cut. Four rounds; five gradient
contexts (center plus four fixed-seed event toggles, or all available toggles
if fewer than four). Measure every singleton toggle around the incumbent;
retain removed events as eligible reinsertions. Use the unchanged mean squared
affine logit residual score and at most eight new probes per round. Accept
actual absolute-probability-error improvements against the fixed full-history
reference. Freeze the four-round rule before this comparison. Include the
one-round version and frozen-gradient four-round remapping control.

Score all keep3 subsets efficiently by projecting native feature differences
through the full feature Jacobian factors; this is algebraically identical to
the previous dense feature-space calculation, not event-gate differentiation.
If there are too few one-swap unvisited proposals, use fewer probes. Do not
change the pool to improve outcomes. Preserve no-op events/zero gradients.

Random8 is evaluated after selectors finish, using a uniform without-replacement
panel of max(512, largest method total replay count) distinct keep3 subsets,
capped at the full subset count. Compute the exact expected minimum for eight
draws from that panel; it is an unbiased Monte Carlo estimate for the full pool,
and exact only when the panel covers the entire pool. Also compare random at
each method's selection-probe and total calibration+selection replay budgets.
The panel's probability-optimal selection supplies its KL for the same selected
subset. Save panel identities and outputs; do not describe its minimum as the
full-pool oracle. Seed fixed at 2026110803 plus target event ID.

Report per-target errors, KL, win/tie/loss, source-node-cluster bootstrap
intervals (targets may share nodes), round traces, costs, native evaluations
and source hashes. All20 targets are retained. Single checkpoint/data prefix;
no broad SOTA claim. No retuning based on this run. CPU one thread, no training.
