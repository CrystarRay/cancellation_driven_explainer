# One authorized candidate, bounded implementation

Current research: frozen native TGN checkpoint and agop_mean_residual_geometry_v1.
User idea: geometry is the scientific core; event selection is downstream
evaluation, compared with original MemExplainer as an independent method.

Source support (repo-local extracted): prior geometry core.py / REPORT.md
defines P A P, equal-dimensional random controls and held-out sensitivity;
native.py / selection.py in agop_mem_native_v1 defines unchanged model,
attribution and exact native objective. These are the source-backed transplant
units. No additional literature or novelty search is claimed in this run.

Hypothesis: projecting target gradients into learned multi-direction memory
spaces improves event fidelity compared with retaining only the mean axis.
Risk: good local capture may not survive large coupled event deletions. Raw
target gradient and surrogate-versus-real diagnostics address this directly.

Pre-run gate: expected scientific value high; runtime feasible on CPU; patch
surface confined to new output directory; no new dependencies; fair-comparison
risk controlled by shared data/protocol and explicit blockwise geometry meaning.
Only one candidate is selected. Full-span,8D,mean,random are frozen ablations,
not outcome-ranked attempts to change the algorithm.
