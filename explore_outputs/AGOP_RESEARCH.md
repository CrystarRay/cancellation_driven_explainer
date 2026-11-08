# AGOP research record

For a concise explanation, read the [English summary](agop_geometry_documentation_v1/summary_en.pdf)
or [speaking script](agop_geometry_documentation_v1/talk_script_en.txt).
The [summary TeX source](agop_geometry_documentation_v1/summary_en.tex) is editable.
The documentation directory also preserves the earlier detailed technical report,
seven vector figures, plot-generation code, and snapshots of the reported tables.

## Latest studies

- [Layer-to-layer feature AGOP](agop_layer_pairs_v1/REPORT_ZH.md):
  eight actual input locations and 32 reachable input/output pairs; representation
  geometry is completed before event selection. Includes 9 development and 9
  validation queries, full/top4/diagonal comparisons, native replay, and random
  search controls. See the [model dimensions](agop_layer_pairs_v1/model_locations.png).
- [Output representation sweep](agop_representation_sweep_v1/REPORT_ZH.md):
  12 output definitions with event-retention inputs, separated from the later
  feature-input study. Reports calibration and replay costs explicitly.
- [Event-gate pre-logit pilot](agop_event_gate_prelogit_v1/REPORT_ZH.md)
  and [real event graph with source rows](../research_outputs/agop_real_graph_example_20261103/README.md).
- [Mean-orthogonal memory geometry](agop_mean_residual_geometry_v1/REPORT.md):
  20 nodes, disjoint fit/test partner queries, and actual equal-norm perturbations.
  The 95.17% result is gradient-energy coverage, not prediction accuracy.
- [Geometry-based event explanation](agop_geometry_explainer_v1/REPORT.md):
  60 queries, three history cutoffs, event budgets 1–5, strict and memory-only
  interventions, and original native MemExplainer attribution. Results are mixed;
  paired uncertainty and severe rank reduction are reported.
- [Native MemExplainer checkpoint and earlier comparison](agop_mem_native_v1/REPORT.md):
  training provenance, native attribution qualification, and baseline experiments.

## Earlier experiments preserved for provenance

These use different model/input/averaging/evaluation settings. Their numbers
should not be pooled with the latest studies as independent replications.

- [Event selection pilot](agop_event_selection_v1/README.md)
- [Direct TGAT diagnostic](agop_direct_tgat_v1/README.md)
- [Validation](agop_validation_v1/REPORT.md)
- [TGN completion](agop_tgn_completion_v1/REPORT.md)
- [Full-matrix comparison](agop_full_matrix_v1/REPORT.md)
- [Response explanation](agop_response_explanation_v1/README.md)
- [Memory geometry](agop_memory_geometry_v1/REPORT.md)
- [Memory mechanism](agop_memory_mechanism_v1/REPORT.md)
- [Temporal sensitivity](agop_memory_temporal_v1/REPORT.md)
- [Memory-to-event bridge](agop_memory_event_bridge_v1/REPORT.md)
- [External comparisons](agop_memory_external_v1/REPORT.md)

## What is stored in Git?

Research code, protocols, source locks, reports, numerical result tables,
figures, and smaller audit artifacts are versioned. Existing repository rules
keep model weights, gradient/state caches, and verbose logs local. Local
dependency installations, raw dataset copies, TeX build products, and raw score
files above 10 MiB are also excluded.

[AGOP_LOCAL_ARTIFACTS.json](AGOP_LOCAL_ARTIFACTS.json) inventories omitted
research artifacts with their sizes and SHA256 hashes. Dependencies, Python
caches and disposable document build files are not part of that inventory.
These newly inventoried files have not been added to the older `artifacts-v1`
release. Their absence means a fresh clone contains the results and reporting
inputs but cannot rerun every model experiment without restoring local assets.

Original audit manifests describe the complete local experiment, including
ignored caches. Some scripts also reference the original external source checkout
paths; these need to be restored or configured for a fresh-machine rerun.
The English summary and bundled reporting plots can be rebuilt without a model.
