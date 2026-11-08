# Frozen changes

- Implement actual feature-to-feature derivatives at eight native model cuts.
- Include pre-logit wrt pre-encoder reads, the user's explicit candidate.
- Include final GRU message/hidden inputs, memory readout, encoder and decoder.
- Keep raw Jacobian coordinate dimensions distinct from event counts.
- Stage1 holds out feature states, validates gradients and compares top4 spaces.
- Stage2 maps true singleton feature changes through those metrics, corrects
  partial-input side paths, and evaluates true event retention afterward.
- Preserve source model and prior experiments; no gate-input AGOP as substitute.
- All source changes and measurements remain candidate-only and auditable.
