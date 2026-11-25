# FEX3 · Explaining a frozen TGN prediction one historical input feature at a time

**Outcome B — the event-corrected midpoint explainer produces inexpensive signed feature explanations with exact event-level totals. Plain midpoint gradients gave better sparse feature-removal explanations on the held-out targets.** The appropriate choice depends on whether a user needs a short list of influential inputs or an allocation that also reconciles exactly across events.

The executable explainer accepts an eligible Wikipedia link query, replays its native prefix (or loads a qualified cache), and returns both the signed score and the address of each historical feature. For query **2145 → 8412**, seed 11, it assigned **−0.1056** to event **134936**, column **64**, and **+0.0527** to event **135015**, column **81**. Individually replacing those inputs with their fitting references raised the logit by **0.1093** and lowered it by **0.0672**, respectively. These features affected the same prediction in opposite directions. [Runnable inference and measured example](FEATURE_ATTRIBUTION.md)

## What was tested

Eight earlier development queries determined the candidate. Twelve new later queries tested it once across frozen Wikipedia Final1985 seeds 11, 29 and 47. The single-event task has 172 raw input coordinates; the two-event task has 344 event–coordinate pairs. Every changed feature affects all its legitimate uses in the native preceding memory-update batch and recursive temporal attention. Feature identity, timestamp, discrete retrieval, unselected features and model parameters stay fixed. Native parity and finite-difference checks passed. Signed explanations and selected IDs were sealed before any evaluation of the final k-feature sets. The 5,280 measured sets share target identities; only twelve targets enter confirmation intervals. [Protocol](BENCHMARK_PROTOCOL.md) · [Numerical validation](NUMERICAL_VALIDATION.md)

V1 takes one gradient halfway between the fitting-mean inputs and the observations. It measures the logit at the four whole-event reference/observed combinations and applies the smallest per-event slope correction that makes the feature contributions sum to each event's measured coalition total. This is a white-box, reference-dependent computational attribution. A published temporal feature-explanation method, TGNNSHAP, already uses hierarchical event and feature credit. The new evidence concerns the cost and accuracy of this specific approximation. [Method](METHOD_V1.md) · [Related work and comparator compatibility](LITERATURE_REVIEW.md)

| Two-event method | Remove selected features ↑ | Retain selected features, error ↓ | Attribution time after replay |
|---|---:|---:|---:|
| V1, event-corrected midpoint | 0.1843 | 0.2162 | 29.6 ms |
| Plain midpoint × difference | **0.1957** | **0.2119** | **12.5 ms** |
| 16-point Integrated Gradients | 0.1852 | 0.2167 | 92.4 ms |
| Event-grouped Owen, four sampled orders | 0.1896 | 0.2162 | 3.13 s |
| Feature ablation | 0.1929 | 0.2248 | 762 ms |
| AGOP-projected gradient × difference | 0.1521 | 0.2710 | 13.6 ms |

Values average four locked feature counts (4, 8, 16, 32). Both faithfulness endpoints use actual forward logit differences. One-event results, equal-dose controls, seed differences and exact eight-cell results are reported separately. [All baselines](BASELINE_COMPARISON.md) · [Paired intervals](tables/paired_intervals.csv) · [Fidelity by feature count](figures/heldout_fidelity.png)

## Final research decisions

1. **Strongest competitors.** For this fixed-event raw-feature game the strongest empirical comparators were midpoint × difference, IG16, individual ablation and budgeted event-grouped Owen. TGNNSHAP is the closest published hierarchical approach. FEX3 measured a matched permutation approximation of its restricted Owen game. An official-port or SOTA comparison remains untested.
2. **Fair granularity.** Both one-edit and two-edit feature explanations qualified. A signed (event ID, original column) pair retains information that pooling the same coordinate across edits can conceal. The numeric reference is meaningful for this frozen model; it cannot establish which words an editor should change.
3. **Does V1 outperform strong baselines?** For the primary two-event finite interventions, **no general superiority**. V1 reduced removal effect relative to midpoint by 0.0114 logit (paired 95% interval 0.0012–0.0232 decrease). Mean retention error was 0.0043 higher. Against IG16, mean removal and retention-error reduction differed by −0.00086 and +0.00051, respectively; those intervals exceeded the prespecified ±0.005 development tolerance.
4. **Mathematical and computational advantage.** V1 enforces exact event totals using one reverse pass and four fixed forward examples, independent of how many cells are ranked. The held-out implementation was about 3.1 times faster than IG16 and about 106 times faster than the four-order Owen estimate. Plain midpoint was faster still. The event-sum identity is guaranteed by construction.
5. **Independent functional evidence.** In exact eight-player games on four confirmation targets, V1 reduced mean absolute individual Owen-credit error from 0.00190 for midpoint to 0.00131, about 31%. The discrete sampler was more accurate at 0.00029. Improved credit allocation on these restricted games coexisted with weaker removal rankings on the full 344-cell explanations.
6. **Generalization.** All three checkpoints passed full-path qualification. All three showed a lower mean two-event removal effect for V1 than midpoint. Differences in retention changed sign across seeds. Stability was high for several methods, with only two confirmation target identities in that diagnostic. The evidence covers recent edits in a single Wikipedia model family.
7. **AGOP's role.** The corrected midpoint uses no AGOP. The inherited projection had lower removal and higher retention error than V1 and plain midpoint. This preserves FEX2's finding about constrained predictive subspaces while giving little reason to use one here when exact gradients are affordable.
8. **Failures.** Enforcing one total per event left considerable freedom in the individual cell allocations. It did not make the short feature lists more influential. Expected completeness of sampled coalition paths also failed to guarantee accurate individual credit. A second revision was unnecessary before confirmation because V1 met the development screen. No revision used the final test results. [Research log](RESEARCH_LOG.md)
9. **Paper decision.** The benchmark, reusable full-path inference and measured speed–allocation tradeoff are useful. Current evidence falls short of a novel or generally superior TGNN feature explainer. Retain V1 where event and feature accounting is an explicit requirement and plain midpoint where rapid sparse discovery is the goal.
10. **Single next experiment.** Freeze both methods on an independent temporal task with multi-commit dependencies and a planted, signed cross-event feature interaction. Test exact subgame credit and removal/retention together against a convergence-checked Owen estimator at a matched runtime budget. [Recommendation](RECOMMENDATION.md)

![Signed feature scores and independently measured singleton effects for the first confirmation query](figures/first_target_historical_features.png)

[Reproduction instructions](REPRODUCE.md) · [Saved feature table](example_features.csv) · [Cost accounting](COMPUTE_COST.md)
