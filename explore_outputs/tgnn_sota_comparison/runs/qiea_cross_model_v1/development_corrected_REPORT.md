# Native deletion counterfactual matrix

Cohort: development; candidate: corrected. Ten fixed cases per cell.
Metric: 100*(p_full-p_deleted), probability percentage points, higher better.

| Dataset | Backbone | Ours | QIEA native | GreeDy native | CoDy adapter | Random native |
|---|---|---:|---:|---:|---:|---:|
| wikipedia | TGAT | 44.3070 | 39.1358 | 39.3297 | 29.1384 | 23.5120 |
| reddit | TGAT | 80.6773 | 89.1714 | 80.1434 | 19.0787 | 23.3225 |
| wikipedia | TGN | 37.3861 | 40.2200 | 28.4313 | 27.8839 | 20.0615 |
| reddit | TGN | 45.8233 | 76.0457 | 67.5254 | 3.2882 | 6.5741 |

Mean beats all four in all cells: **False**.
Independent replay: 200 explanations; max probability error 0.0.

TGN uses the original frozen checkpoint memory; no historical memory rollout. CoDy uses official search plus the disclosed QIEA/cap adapter. Random is best-of-500, not a SOTA method.
GreeDy preserves its original rounded budget; mismatched rows below prevent an exact equal-cap claim. Surrogate evaluations are additional computation, not free model calls.
Ten query-bootstrap intervals are preliminary and not evidence of general SOTA superiority. Development means cannot be treated as independent confirmation.

## tgat_wikipedia
GreeDy cap mismatch rows: []

- vs qiea: +5.1712 pp; 95% CI [0.12862213701009795, 14.911210834980011]; W/T/L 4/6/0.
- vs greedy: +4.9774 pp; 95% CI [0.0, 14.892421960830688]; W/T/L 3/7/0.
- vs cody: +15.1686 pp; 95% CI [5.341986976447516, 27.04158955911407]; W/T/L 7/3/0.
- vs random: +20.7950 pp; 95% CI [6.722777233517263, 38.32503034587717]; W/T/L 10/0/0.

## tgat_reddit
GreeDy cap mismatch rows: [1, 2, 6, 9]

- vs qiea: -8.4940 pp; 95% CI [-27.987847324087852, 2.837986718343018]; W/T/L 7/0/3.
- vs greedy: +0.5339 pp; 95% CI [-0.7015126559508644, 2.253725621850208]; W/T/L 7/0/3.
- vs cody: +61.5986 pp; 95% CI [43.77576961757222, 79.23867484087896]; W/T/L 10/0/0.
- vs random: +57.3548 pp; 95% CI [38.747940197437856, 75.54302569856009]; W/T/L 10/0/0.

## tgn_wikipedia
GreeDy cap mismatch rows: [3, 5, 6, 7, 9]

- vs qiea: -2.8339 pp; 95% CI [-11.351942382752895, 5.65422248095274]; W/T/L 2/4/4.
- vs greedy: +8.9548 pp; 95% CI [-7.604029178619385, 29.725633092224584]; W/T/L 3/2/5.
- vs cody: +9.5021 pp; 95% CI [-0.8165455609560007, 21.168893376365293]; W/T/L 5/3/2.
- vs random: +17.3246 pp; 95% CI [3.9704928621649747, 35.23675815202296]; W/T/L 9/0/1.

## tgn_reddit
GreeDy cap mismatch rows: [0, 1, 3, 6, 7, 8]

- vs qiea: -30.2224 pp; 95% CI [-49.46402126085013, -12.519706433638955]; W/T/L 1/0/9.
- vs greedy: -21.7021 pp; 95% CI [-40.75197064969689, -6.223483750596644]; W/T/L 0/0/10.
- vs cody: +42.5351 pp; 95% CI [24.88584165275097, 59.4312110543251]; W/T/L 10/0/0.
- vs random: +39.2492 pp; 95% CI [21.843032717704773, 56.26478794962167]; W/T/L 10/0/0.

