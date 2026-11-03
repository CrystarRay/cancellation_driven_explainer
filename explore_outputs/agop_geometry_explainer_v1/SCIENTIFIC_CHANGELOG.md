# Scientific meaning

One prespecified candidate: use partner-fitted nodewise memory geometry as a
subspace for the current target gradient, then predict event-subset effects.
This transfers the mean-orthogonal geometry idea to an independent explainer.
No MemExplainer contributions are inputs to this candidate.

Compared with the earlier native prototype, geometry now averages other partner
queries, uses172D blocks, and projects the target gradient rather than minimizing
context-averaged squared responses. Compared with the95.17% mechanism study,
the conditioning is candidate-only memory; event removal is a finite recurrent
intervention with changing neighbour reads. Transfer is an empirical hypothesis.

Exact surrogate subset search removes the earlier beam-search approximation.
Native attribution and its selection objective are unchanged. All new methods
are evaluated on common cases, candidates, budgets and interventions.

No novelty, SOTA or paper-reproduction claim is assumed.
