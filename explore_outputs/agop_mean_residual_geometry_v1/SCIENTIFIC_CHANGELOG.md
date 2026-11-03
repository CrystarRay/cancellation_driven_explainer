# Scientific changes from the current native anchor

- Research endpoint is held-out prediction sensitivity beyond the mean gradient,
  rather than event-retention fidelity.
- Full history to140000 and20 new structurally selected anchors replace the
  candidate-only memory states of the prior selection study.
- Partner-averaged172D input geometry replaces context-averaged multi-node
  geometry. The original model, checkpoint and ordinary autograd are fixed.
- P A P removes the mean direction before fitting residual directions. This
  explicitly distinguishes multidirectional sensitivity from cancellation
  along a single direction.
- Synthetic equal-norm state interventions validate sensitivity; they do not
  claim feasible event counterfactuals, compressed memories or causal semantics.

No candidate training or benchmark expansion is performed.
