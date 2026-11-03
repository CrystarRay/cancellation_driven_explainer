# Direct TGAT event-importance comparison

**Primary AGOP development signal: not met.** Frozen Wikipedia/TGAT, 20 previously inspected queries, all sampled historical events (mean 57.1/query). This is a pilot against simple attribution baselines, not a comparison with official temporal explainers.

Gradients come directly from native TGAT with event-ID gates multiplying node/edge/time message tokens at every sampled occurrence. All-one gates preserve the original computation. Zero-amplitude messages are not native event deletion. Earlier multilinear cache scores are not used.

## Common native evaluation

Primary: within-query Spearman correlation with absolute native single-event removal effects. Secondary columns: absolute native logit change after removing the highest-ranked fraction, larger indicating stronger joint influence. Removal uses the same recent-K/filter/no-backfill evaluator for every method. No prediction-flip objective or class filtering.

| Method | Mean Spearman [95% interval] | Remove 10% | Remove 25% | Remove 50% |
|---|---:|---:|---:|---:|
| random | -0.004 [-0.015, 0.007] | 0.3381 | 0.7242 | 1.4874 |
| recent | 0.415 [0.298, 0.533] | 2.6360 | 3.8156 | 4.5562 |
| attention_sum | 0.566 [0.473, 0.654] | 1.6049 | 2.8221 | 2.9712 |
| gradient | 0.815 [0.788, 0.840] | 2.2345 | 2.8817 | 3.3416 |
| mean_gradient | 0.812 [0.784, 0.838] | 1.9878 | 2.4943 | 3.1410 |
| integrated_gradients | 0.702 [0.654, 0.748] | 2.1755 | 2.7578 | 3.8474 |
| agop_diagonal | 0.837 [0.810, 0.862] | 2.4525 | 2.2750 | 3.5040 |
| agop_rank2 | 0.830 [0.804, 0.853] | 2.4525 | 2.3553 | 3.3243 |

![Direct attribution comparison](comparison.png)

Random averages 32 rankings, never chooses the best. Attention averages heads and sums all layer/occurrence weights. The diagonal AGOP score is exactly average squared gradient; rank-2 is the fixed activity score from the top two eigenpairs. Both use the same 16 near-one gate contexts. Mean gradient is a matched context-averaging control.

## Fixed primary comparisons

Positive differences favor agop_rank2; uncertainty resamples queries.

- Versus gradient: mean Spearman gain 0.0145, paired 95% interval [0.0054, 0.0246].

- Versus mean_gradient: mean Spearman gain 0.0178, paired 95% interval [0.0085, 0.0286].

- Versus agop_diagonal: mean Spearman gain -0.0080, paired 95% interval [-0.0128, -0.0035].

- Versus integrated_gradients: mean Spearman gain 0.1275, paired 95% interval [0.0901, 0.1647].

## Implementation and numerical checks

All-one identity maximum error: 0; 40/40 directional derivative checks passed. Independent occurrence traces matched, finder/hooks were restored, and original model/data hashes were verified.
1 coarse derivative checks required agreement at BOTH smaller finite-difference steps under the unchanged tolerance. The original partial run and step-size investigation are preserved; the engineering refinement preceded native-removal evaluation and changed no method scores.
A separately loaded model replayed all 3365 distinct evaluated histories, maximum difference 0 logit. This is an implementation audit by the same agent.
Integrated Gradients used 64 midpoint steps from zero-message amplitude to the original graph. Absolute completeness residual: mean 0.01327, max 0.03644 logit; median relative residual 0.58%. This finite integration approximation and nonempty-graph baseline must be considered when interpreting its scores.

## Cost

Scoring: 1724 gated forwards and 1620 backwards, plus 20 native baseline/attention forwards, in 26.73 seconds. Native evaluation: 3365 forwards in 30.76 seconds. Replay adds 3365 forwards.
Measured totals: ordinary gradient 0.35s; shared AGOP/mean-context estimation and eigenscore 5.07s; IG 20.14s. Sampling/attention preparation and common evaluation are reported separately. Budgets differ; no equal-runtime or efficiency-superiority claim.

## Limits

This is a factual unsigned event-salience comparison. It does not return supporting-only evidence or an optimized counterfactual. Absolute joint effects can cancel and need not track single-event rank correlation. Structural deletion differs from continuous message suppression; the common native evaluator exposes that gap.
The same 20 development targets were inspected in previous projects, but scores were saved before measuring this pilot's full-candidate native removal outcomes. No independent target generalization, planted-rule recovery or SOTA/novelty claim. TempME, TGNNExplainer and temporal Shapley have not been integrated or run here.
Scores, signed gradients, contexts, AGOPs, actual native outcomes, per-query metrics and audit records are preserved. No method versions were retuned after outcomes.
