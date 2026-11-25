# Which selected historical inputs changed the prediction?

Remove the selected coordinates by replacing them with their fitting means, or retain those coordinates and replace the other candidates. Both operations preserve the original events in the frozen TGN. Logits for the final sets were collected after sealing each explanation. At Level 1 the second event stays observed throughout, including in the reference; at Level 2 both are variable.

| Feature count | V1 removal ↑ | IG16 removal ↑ | V1 retention error ↓ | IG16 retention error ↓ |
|---|---:|---:|---:|---:|
| 4 | 0.1230 | 0.1159 | 0.2837 | 0.2948 |
| 8 | 0.1593 | 0.1619 | 0.2523 | 0.2457 |
| 16 | 0.1963 | 0.2043 | 0.1972 | 0.1978 |
| 32 | 0.2587 | 0.2586 | 0.1314 | 0.1285 |

The two-event paired V1−IG16 removal contrast was −0.00086 [−0.00765, +0.00590]. The retention-error reduction was +0.00051 [−0.00751, +0.00821]. The point estimates met the development tolerance of 0.005. Both intervals extend outside that margin; the pilot does not establish statistical noninferiority. Relative to midpoint, removal decreased by 0.01139 [0.00120, 0.02323 decrease] and equal-norm removal decreased by 0.00173 [0.00018, 0.00373 decrease]. Mean retention error increased by 0.00430, with paired error-reduction interval [−0.01319, +0.00319]. For one-event explanations, IG16 achieved removal 0.1041 and retention error 0.0775 versus V1's 0.1011 and 0.0816. IG16's single-event retention error was smaller on all twelve target averages.

For two-event V1, the average signed removal was +0.0547 logit and its average absolute size was 0.1843. The distinction matters when features or queries have opposite signs. The first chronological example demonstrates actual signed forward effects of identified historical input columns. [Example and exact inputs](FEATURE_ATTRIBUTION.md)

## A separate exact feature-credit test

On four prespecified held-out links across all three seeds, hold all but four coordinates per event at their observed values. Enumerate all 256 possible feature coalitions and compute exact two-group Owen values for these eight players. The independent validator reproduced them by enumerating all 1,152 allowed permutations. Within these subgames the mean absolute coordinate errors were 0.00190 for midpoint, 0.00131 for V1, 0.00117 for IG16 and 0.00029 for the sampled Owen estimator. All four target averages favored V1 over midpoint and favored sampled Owen over V1. V1's aggregate error was about 31% lower than midpoint's. This is evidence about allocating finite credit among eight specified features, distinct from selecting high-effect sets from 344. In the full-input game V1's constraint forces the event sums algebraically, while the exact coordinate subgame tests an allocation the constraint does not force.

Seed-specific two-event V1 removal means were 0.1721, 0.2207 and 0.1602. All were smaller than their corresponding midpoint means. V1 retention errors were 0.1626, 0.3407 and 0.1452. Seed 11 favored V1 over midpoint on retention while seeds 29 and 47 favored midpoint. All primary intervals cluster the twelve query identities, retaining the four budgets and three seeds together. The exact-game sample of four targets is smaller.

[Budget curves](figures/heldout_fidelity.png) · [Paired intervals](tables/paired_intervals.csv) · [Exact subgame results](tables/subgame.csv)
