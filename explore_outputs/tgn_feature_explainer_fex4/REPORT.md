# FEX4 · Historical feature explanation on a frozen Wikipedia TGN

**Outcome B — partial progress.** A full-path AGOP explainer can assign a signed score to each original feature of two historical edits in about 27 ms per cached query. It improved removal faithfulness over the inherited AGOP projection. Its distinguishing ingredient, using predictive geometry to allocate credit inside an event, produced almost the same mean removal as an identity matrix and worse mean retention. **The benchmark does not justify an AGOP-specific explainer paper.**

## Direct comparison

Twelve new chronological link queries were evaluated on Wikipedia TGN Final1985 seeds 11, 29 and 47. All methods ranked the same two structurally selected edits, comprising 344 event–feature coordinates. Feature sets of size 4, 8, 16 and 32 were sealed before native forward interventions. The first two metrics average the four sizes, three seeds and twelve queries. Times are medians after the native context was available.

| Explainer | Feature removal ↑ | Retention error ↓ | Attribution time |
|---|---:|---:|---:|
| AGOP secant, full metric | 0.17458 | 0.16396 | 26.8 ms |
| Same correction, identity metric | 0.17448 | 0.15995 | 27.0 ms |
| Midpoint gradient × difference | 0.17741 | 0.16175 | 11.8 ms |
| Integrated Gradients, 16 points | 0.16959 | 0.15806 | 96.3 ms |
| Gradient × difference | 0.16638 | 0.16815 | 13.6 ms |
| TGNNSHAP author-solver port | 0.16889 | 0.15719 | 4.265 s |
| Flat KernelSHAP | 0.17147 | 0.15601 | 1.916 s |
| Single-coordinate ablation | 0.18091 | 0.15365 | 0.844 s |
| Inherited rank-16 AGOP projection | 0.14417 | 0.17392 | 13.7 ms |

Removal is the absolute logit change after replacing selected cells. Retention error is the absolute difference from the original logit when only selected cells are kept within the two donor rows. Against TGNNSHAP the paired AGOP removal gain was **+0.00569** (target-cluster 95% interval −0.00554 to +0.01783). AGOP's retention error was **0.00677 higher** (−0.00411 to +0.01950). Against the identity metric, the removal gain was **+0.00011** (−0.00227 to +0.00231). Twelve targets do not establish equivalence or a consistent win. [All 14 methods and budget curves](FAITHFULNESS_RESULTS.md) · [Paired estimates](STATISTICAL_ANALYSIS.md) · [Offline and online costs](COMPUTE_COST.md)

## A concrete feature explanation

For held-out query 135462, target 3324 → 9206, seed 11, the native logit was 3.69983. The donors were events 135404 and 135428. AGOP assigned its four largest absolute scores to columns 12, 98, 5 and 18 of event 135428. Column 12 received **+0.41739**. Replacing just that column by its earlier fitting mean reduced the logit by **0.48745**. Column 50 received **−0.12844**, and replacing it increased the logit by **0.09403**. Replacing the top four together reduced the logit to **2.84397**. Keeping only those four within the two donor rows gave **3.89234**. These addresses identify original model inputs; the data do not supply verified word-level interpretations for them. [Signed attribution and actual singleton interventions](tables/example_explanation.csv) · [Working explainer](AGOP_EXPLAINER.md)

## What was measured

The explainer differentiates both raw feature rows through the original selected GRU messages, affected memories and all retrieved temporal-attention appearances. It uses one joint midpoint gradient, the full prior fitted to 36 earlier raw-feature gradients per seed and four observed/reference whole-event logits. The four logits determine each event's total two-player credit. The fitted metric allocates the correction across that event's 172 coordinates. This construction guarantees event sums; only independent interventions and exact small games test individual credits. No history was deleted, no predictor parameters changed and no final k-feature outcomes entered selection. [Method](AGOP_EXPLAINER.md) · [Feature and replay audit](FEATURE_INTERVENTIONS.md)

All 36 contexts passed full, reference and partial-replacement parity against native chronological replay, with absolute differences at most **6.67 × 10⁻¹⁵**. Maximum centered finite-difference gradient error was **3.98 × 10⁻¹⁰**. An independent replay reproduced 54 selected-group logits within **4.33 × 10⁻¹⁵**. On exact two-event, eight-feature games, mean absolute error against Owen credits was **0.001194 for AGOP**, **0.001114 for isotropic secant**, **0.000750 for IG16** and **0.0000264 for the temporal solver**. Flat KernelSHAP recovered exact flat Shapley to machine precision at this small size. These accuracy results concern signed credit, independently of the 344-cell ranking experiment. [Exact games and figure](ATTRIBUTION_ACCURACY.md)

## Answers to the ten research questions

1. **Published temporal methods.** The actual TGNNSHAP author feature solver ran with a native valuation adapter and pinned SHAP library. The original DyGLib configuration, structure/time players and probability output differ from this fixed-event raw-feature logit task. FiF/NRM's reported relevance aggregates walks by event; no qualified comparable 344-cell implementation was located. Its head-to-head comparison remains unexecuted. [Literature and code audit](LITERATURE_AND_CODE_AUDIT.md)
2. **Temporal feature attribution.** AGOP and the adapted temporal solver split the two mean sparse-fidelity endpoints. The temporal solver had roughly 45× smaller absolute Owen credit error in exact small games.
3. **General feature explainers.** Midpoint and singleton ablation had better mean finite removal and retention than AGOP. IG16 and KernelSHAP had lower retention error. AGOP had better point estimates than observed-gradient × difference on both endpoints, with intervals spanning zero.
4. **Finite intervention gains.** Compared with inherited AGOP, mean removal improved by 0.03041 (95% interval 0.00907 to 0.05229). Retention error fell by 0.00996 (interval −0.00947 to 0.03138 for improvement). The inherited comparison also changes the gradient point and available whole-event logits. The matched identity comparison isolates the metric.
5. **Quality versus cost.** The AGOP revision used five forward rows including the differentiated midpoint, versus 1,652 rows for temporal Owen. The 36 fitting gradients per seed add offline cost. For a sparse explanation midpoint used one forward/backward row and had slightly better mean fidelity, removing the practical case for a unique AGOP advantage.
6. **More than one historical row.** Every primary explanation preserves both event IDs. Two further development links qualified across two successive native memory commits. At seed 11 AGOP and midpoint selected identical coordinates for both targets at all four budgets. This demonstrates two-commit feasibility; predictive quality across long histories remains open. [Cross-commit measurements](cross_batch/fidelity.csv)
7. **Across checkpoints and queries.** All target–seed combinations passed qualification. AGOP beat the temporal solver on both mean endpoints for seed 11, lost on both for seed 29 and split them for seed 47. The sampling unit is the target query. Eight earlier batch windows and eight fitting feature-vector values reappear despite fresh query and donor IDs. The experiment establishes same-stream transfer, with substantial between-target variation.
8. **Distinctive contribution.** The AGOP metric gives a well-defined signed allocation consistent with both event totals. The identity-metric control performed comparably, with lower mean retention error and lower exact Owen error. A distinctive predictive benefit from the learned metric remains unsupported.
9. **Failures and lessons.** A low-rank shared projection lost query-specific feature information. Correcting event totals improved some results but did not uniquely identify individual credits. Small semantic-preserving serialization checks also exposed sampling variation in SHAP rankings. The frozen native replay checks point away from broken pathway coverage as an explanation of these losses. [Failure analysis](FAILURE_ANALYSIS.md)
10. **Paper decision.** Preserve the working feature interface, public-method adapter, exact games and independent intervention harness. Close this bounded AGOP method comparison. A positive paper claim would need an independently confirmed benefit over midpoint and isotropic controls on another temporal feature task. [Recommendation](RECOMMENDATION.md)

[Reproduce the benchmark](REPRODUCE.md) · [Research and decision log](RESEARCH_LOG.md) · [Data and tables](tables/)
