# Scientific changelog, frozen before execution

- Expand output/metric choices to twelve, keeping gates and replay fixed.
- Keep previous six cases as development; add next six per cutoff for validation.
- Capture actual endpoint memory, embeddings, preactivation and prelogit.
- Replace single-seed random search with exact expected best-of-k control.
- Add probability-relevance, representation-fidelity and context-stability metrics.
- Audit decoder pullback equivalence and coordinate/nullspace behavior.
- Preserve all failures/variants; keep native model and prior experiment intact.
- No RFM fitting, no neural training, no new dataset or benchmark claim.
