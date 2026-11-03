# Scientific change log

- Researcher clarified that an AGOP explanation need not be a counterfactual
  explainer. The new scope is response geometry rather than a deletion subset,
  prediction flip, or prediction-preserving compression.
- Keep the already-defined query-local event-probability coordinates and
  multilinear expected-logit function to make an immediate cached prototype.
  Do not silently reinterpret this as raw event-feature attribution.
- Report M=mu mu^T+C. Include mu because AGOP alone loses global gradient sign;
  report C to distinguish response variability from a stable average direction.
  Changes in response magnitude along mu are separated from new directions.
- Profile each query independently. Eigenvectors from different event panels
  do not share semantic coordinates and are never directly averaged.
- Evaluate sensitivity-subspace coverage on the existing 16 extra contexts,
  compared with a same-dimension mean-gradient direction. Reusing observed
  gradients for projection is explicitly descriptive, not predictive validation.
- The example is the first parent-plan query, fixed before new summaries.
  Event endpoints and timestamps come from the hash-verified original dataset.
- Three analytic checks cover constant responses, zero-mean opposing responses,
  and sign inversion. Input hashes, original AGOPs and moment decomposition are
  checked before reporting the profiles. No training or new native/gradient calls.
- Primary literature establishes active-subspace directions and activity scores;
  prior AGOP attribution also exists. This is a possible explanation target and
  prototype, not a verified method contribution or new theory.
