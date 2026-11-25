# Accuracy against exhaustive feature games

**On the four new targets the adapted TGNNSHAP feature solver gave the closest estimates of event-grouped Owen credits, with mean absolute error 0.0000264 logit units.** The AGOP midpoint secant gave 0.001194, compared with 0.001114 for the same correction with identity geometry. Mean absolute exact Owen credit was 0.02810. All these measurements concern eight coordinates with the remaining historical features fixed.

## Two definitions of credit

Each target has two structurally chosen historical event IDs, with 172 original input coordinates each. Under the registered rule, each event supplies its two largest raw deviations from the fitting reference plus two other nonzero deviations sampled deterministically. Within this eight-coordinate game, an included cell takes its observed value and an excluded cell takes its fitting-reference value. The other 336 cells stay observed, and all event identities and timestamps remain fixed. Each method is evaluated anew on this reference. The inherited AGOP, gradient covariance and PCA projections retain their original 172-dimensional ambient bases separately for each event. Their output credits are multiplied by the displacement, which is zero outside the eight active cells.

Flat Shapley averages each coordinate's signed marginal change across all 40,320 feature orderings. Owen averages the marginal change over the 1,152 orderings that keep the four coordinates of each event together. This difference in ordering changes how cross-event interactions are allocated. The mean absolute gap between the two exact answers was 0.0002172 on confirmation, reaching 0.001715 for a single coordinate. Exact sums in both games equal the signed logit difference between the observed input and the eight-cell reference. The code independently rederived both answers by explicit permutation and checked them against weighted subset formulas at float64 tolerance.

Confirmation used queries 135462, 137160, 139683 and 141879 with all three Final1985 seeds. The estimator arrays were saved and hashed before the 256 native coalition values were enumerated for each held-out query and seed. The four development queries reused FEX3's native coalition tables and qualified baseline scores. KernelSHAP has enough samples to enumerate the flat game at this size. The adapted TGNNSHAP solver can enumerate the inner feature regression for four changing features per event and still samples the outer event arrangements. Both advantages diminish when more coordinates are active. The 344-coordinate main benchmark tests finite feature selection in that larger setting.

## Measured errors

Each entry is the mean absolute error of an individual signed feature credit, in logit units. All comparisons weight each query equally and average its three fixed checkpoints. A raw slope and a feature-reference distance alone have different units, so this table gives reference-scaled gradient credits. None of the models were retrained.

| Signed attribution method | Development Owen | Held-out Owen | Held-out flat Shapley |
|---|---:|---:|---:|
| Adapted TGNNSHAP feature solver | 0.0000170 | **0.0000264** | 0.000224 |
| Flat KernelSHAP | 0.000111 | 0.000217 | **2.20 × 10⁻¹⁶** |
| Four grouped Owen orders | 0.000178 | 0.000310 | 0.000381 |
| Integrated Gradients, 16 points | 0.000252 | 0.000750 | 0.000659 |
| Isotropic midpoint secant | 0.000426 | 0.001114 | 0.001076 |
| AGOP midpoint secant | 0.000439 | 0.001194 | 0.001151 |
| Midpoint gradient × difference | 0.000532 | 0.001691 | 0.001623 |
| Singleton ablation | 0.000844 | 0.003155 | 0.003054 |
| Local gradient × difference | 0.001553 | 0.004812 | 0.004771 |
| AGOP projection, rank 16 | 0.008445 | 0.018729 | 0.018746 |
| Centered covariance projection, rank 16 | 0.008989 | 0.019117 | 0.019134 |
| PCA projection, rank 16 | 0.016231 | 0.019584 | 0.019605 |

The AGOP secant and the temporal solver had the same mean within-query signed rank correlation with Owen credits, 0.998. Their absolute credit errors differed by a factor of 45. Ranking and numerical credit accuracy answer different questions. The held-out Owen MAE of AGOP secant exceeded that of the temporal solver for seeds 11, 29 and 47 individually. The paired AGOP-minus-isotropic MAE difference was +0.0000794, with a descriptive target-cluster bootstrap interval of [−0.0000528, +0.000212]. AGOP minus plain midpoint was −0.000498 [−0.000929, −0.000110]. These intervals resample only four independent target IDs. The measurements support reconciliation to measured group totals and provide little evidence that the AGOP metric improves credit accuracy.

![Each circle is a target mean over seeds, and diamonds are overall means. Errors below 1e-7 are drawn at 1e-7 for visibility.](figures/eight_cell_credit_errors.png)

The cooperative-game values are exact for this feature-reference intervention. They do not provide externally annotated semantic credit. Selection fidelity on the 344-coordinate task is reported separately.

## Reproduction and raw measurements

Run `source/accuracy.py dev SEED` and `source/accuracy.py test SEED` for seeds 11, 29 and 47, followed by `source/accuracy.py summarize`, in the same environment as the main harness. The held-out path verifies qualification through the registered context loader. Under `accuracy/{dev,test}/seed*/q*/`, each archive contains the actual cell IDs, input and reference values, all 256 logits, both exact answers, the score seal and the signed estimates. [Per-feature outputs](tables/eight_cell_credits.csv) · [Per-query metrics](tables/eight_cell_metrics.csv) · [Per-seed means](tables/eight_cell_seed_summary.csv) · [Paired differences](tables/eight_cell_paired.csv) · [Game definition gaps](tables/eight_cell_game_differences.csv).
