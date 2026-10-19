# Native deletion counterfactual matrix

Cohort: development; candidate: ours. Ten fixed cases per cell.
Metric: 100*(p_full-p_deleted), probability percentage points, higher better.

| Dataset | Backbone | Ours | QIEA native | GreeDy native | CoDy adapter | Random native |
|---|---|---:|---:|---:|---:|---:|
| wikipedia | TGAT | 44.1977 | 39.1358 | 39.3297 | 29.1384 | 23.5120 |
| reddit | TGAT | 79.6638 | 89.1714 | 80.1434 | 19.0787 | 23.3225 |
| wikipedia | TGN | 19.5923 | 40.2200 | 28.4313 | 27.8839 | 20.0615 |
| reddit | TGN | 40.7528 | 76.0457 | 67.5254 | 3.2882 | 6.5741 |

Mean beats all four in all cells: **False**.
Independent replay: 200 explanations; max probability error 0.0.

TGN uses the original frozen checkpoint memory; no historical memory rollout. CoDy uses official search plus the disclosed QIEA/cap adapter. Random is best-of-500, not a SOTA method.
GreeDy preserves its original rounded budget; mismatched rows below prevent an exact equal-cap claim. Surrogate evaluations are additional computation, not free model calls.
Ten query-bootstrap intervals are preliminary and not evidence of general SOTA superiority. Development means cannot be treated as independent confirmation.

## tgat_wikipedia
GreeDy cap mismatch rows: []

- vs qiea: +5.0619 pp; 95% CI [-0.08601069450378418, 14.852396015776321]; W/T/L 4/3/3.
- vs greedy: +4.8680 pp; 95% CI [-0.3023993968963623, 14.888932832982391]; W/T/L 2/6/2.
- vs cody: +15.0593 pp; 95% CI [5.186110779410228, 26.952305957674973]; W/T/L 7/2/1.
- vs random: +20.6857 pp; 95% CI [6.585819699248532, 38.24084922127076]; W/T/L 10/0/0.

## tgat_reddit
GreeDy cap mismatch rows: [1, 2, 6, 9]

- vs qiea: -9.5076 pp; 95% CI [-29.19520276777621, 1.9364104630094512]; W/T/L 4/0/6.
- vs greedy: -0.4797 pp; 95% CI [-2.4504893026996797, 1.4738050171054053]; W/T/L 2/0/8.
- vs cody: +60.5851 pp; 95% CI [42.632642681397556, 78.54968891418866]; W/T/L 10/0/0.
- vs random: +56.3412 pp; 95% CI [37.58093880153319, 74.63284228824341]; W/T/L 10/0/0.

## tgn_wikipedia
GreeDy cap mismatch rows: [3, 5, 6, 7, 9]

- vs qiea: -20.6277 pp; 95% CI [-43.179227121174335, -1.4844852685928345]; W/T/L 1/2/7.
- vs greedy: -8.8390 pp; 95% CI [-23.664478801190853, 3.764698863029479]; W/T/L 1/1/8.
- vs cody: -8.2917 pp; 95% CI [-22.87328202277422, 4.545841202139849]; W/T/L 1/3/6.
- vs random: -0.4692 pp; 95% CI [-13.555662535130978, 11.766944020986553]; W/T/L 5/0/5.

## tgn_reddit
GreeDy cap mismatch rows: [0, 1, 3, 6, 7, 8]

- vs qiea: -35.2929 pp; 95% CI [-53.26166815822944, -18.056203077081594]; W/T/L 1/0/9.
- vs greedy: -26.7726 pp; 95% CI [-44.82597663067281, -11.025582663714886]; W/T/L 0/0/10.
- vs cody: +37.4646 pp; 95% CI [19.718001116998494, 55.87178089097142]; W/T/L 9/0/1.
- vs random: +34.1787 pp; 95% CI [16.754759766161442, 52.127595618367195]; W/T/L 8/0/2.

