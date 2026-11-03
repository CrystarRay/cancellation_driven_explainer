# A response-based AGOP explanation

This prototype explains a query's sensitivity to historical event availability. It does not return a counterfactual or optimized event subset.

M = mean(g g^T) = mu mu^T + C: mu is the signed average response, and C describes context variation of that response. The output is a geometric sensitivity description, not a causal or semantic account of the prediction.

## What the cached 20-query profiles show

Mean-gradient energy fraction: 96.15%. Context-variation fraction: 3.85%; variation outside the mean direction accounts for 2.88% of total gradient energy.
On 16 held-out contexts/query, the AGOP top-1 direction covers 96.22% of gradient energy; the mean-gradient direction covers 96.23%; top-2 AGOP covers 98.29%.
Paired top-1 minus mean-direction difference: -0.012 percentage points, query-bootstrap interval [-0.066, 0.028]. Zero-mean profiles: 0.

These contexts and targets were previously inspected. Coverage projects observed held-out gradients into the fitted subspace; it is not independent prediction accuracy, logit reconstruction or semantic validation.

## Example query 150009: 3691 → 9215

The first original plan query was chosen before these summaries were computed. Positive mean derivatives mean increasing event retention probability raises the expected logit on average across the sampled contexts. They are not additive attributions to the actual full-history logit.

| Event | Endpoints | Lag / dataset time units | Mean response | Context SD | Positive-context fraction | Leading-mode loading |
|---|---|---:|---:|---:|---:|---:|
| 129238 | 3691 → 8470 | 366095.0 | 0.0559 | 0.0249 | 100.0% | 0.0103 |
| 130299 | 3691 → 8512 | 351317.0 | -0.1871 | 0.0818 | 0.0% | -0.0347 |
| 130381 | 3691 → 8512 | 350352.0 | -0.1580 | 0.1101 | 6.2% | -0.0292 |
| 133646 | 3691 → 8470 | 294711.0 | 0.1274 | 0.1231 | 81.2% | 0.0239 |
| 148349 | 7900 → 9215 | 29541.0 | -0.1674 | 0.0818 | 0.0% | -0.0311 |
| 148564 | 7900 → 9215 | 26790.0 | 0.0291 | 0.1008 | 50.0% | 0.0051 |
| 149621 | 443 → 9215 | 8190.0 | -0.3379 | 0.2324 | 0.0% | -0.0625 |
| 150008 | 3691 → 9215 | 44.0 | 5.3405 | 0.3599 | 100.0% | 0.9962 |

![Response geometry and coverage](response_profile.png)

A mode's eigenvector sign is arbitrary; it is oriented for display using the mean gradient. Loadings identify coordinated changes in event-retention probabilities, not semantic event concepts or interaction effects. Input coordinates belong to this query's 8-event panel and cannot be compared directly with another query's event coordinates.

## Research positioning

Gradient-second-moment eigendirections are established active-subspace tools ([Constantine and Gleich](https://arxiv.org/abs/1408.0545)); activity scores also have prior work ([Constantine and Diaz](https://arxiv.org/abs/1510.04361)). AGOP attribution is already studied for image classifiers ([Katakam](https://arxiv.org/abs/2605.12816)). This prototype is not a verified novel method.
The possible research target is a useful and validated query-specific account of temporal response structure, including when context changes sensitivity direction rather than just magnitude. A spectrum or heatmap alone does not establish that contribution.

No new training, targets, native outputs or gradients. Parent audit, input hashes, moment identities and original AGOP matrices are checked. Profiles and signed/variable components are retained in JSON; the standalone figure is available as PNG and PDF. Earlier selection results remain unchanged.
