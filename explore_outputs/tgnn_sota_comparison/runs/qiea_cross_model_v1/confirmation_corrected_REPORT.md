# Native deletion counterfactual matrix

Cohort: confirmation; candidate: corrected. Ten fixed cases per cell.
Metric: 100*(p_full-p_deleted), probability percentage points, higher better.

| Dataset | Backbone | Ours | QIEA native | GreeDy native | CoDy adapter | Random native |
|---|---|---:|---:|---:|---:|---:|
| wikipedia | TGAT | 22.5676 | 30.8664 | 23.6275 | 14.4890 | 17.9550 |
| reddit | TGAT | 73.9931 | 72.8515 | 72.3590 | 22.4485 | 14.9865 |
| wikipedia | TGN | 33.9989 | 42.5045 | 32.0670 | 30.8448 | 30.9712 |
| reddit | TGN | 41.1114 | 69.6199 | 56.4857 | 10.7818 | 10.3847 |

Mean beats all four in all cells: **False**.
Independent replay: 200 explanations; max probability error 0.0.

TGN uses the original frozen checkpoint memory; no historical memory rollout. CoDy uses official search plus the disclosed QIEA/cap adapter. Random is best-of-500, not a SOTA method.
GreeDy preserves its original rounded budget; mismatched rows below prevent an exact equal-cap claim. Surrogate evaluations are additional computation, not free model calls.
Ten query-bootstrap intervals are preliminary and not evidence of general SOTA superiority. Development means cannot be treated as independent confirmation.

## tgat_wikipedia
GreeDy cap mismatch rows: [0, 3, 5, 6]

- vs qiea: -8.2987 pp; 95% CI [-24.99289207160473, 0.07994204759597778]; W/T/L 2/7/1.
- vs greedy: -1.0598 pp; 95% CI [-2.4462774919811636, -0.10403573513031006]; W/T/L 1/5/4.
- vs cody: +8.0786 pp; 95% CI [0.8282266557216644, 17.030365578830242]; W/T/L 6/4/0.
- vs random: +4.6126 pp; 95% CI [0.7977631348185241, 10.083460197085511]; W/T/L 10/0/0.

## tgat_reddit
GreeDy cap mismatch rows: [1, 3, 7]

- vs qiea: +1.1416 pp; 95% CI [-0.2983602617823635, 3.707707759418554]; W/T/L 7/1/2.
- vs greedy: +1.6341 pp; 95% CI [0.0028821667365264148, 4.477312294604417]; W/T/L 5/2/3.
- vs cody: +51.5445 pp; 95% CI [28.02012730549177, 74.73010792330024]; W/T/L 10/0/0.
- vs random: +59.0065 pp; 95% CI [37.05059555121625, 79.81724603139446]; W/T/L 10/0/0.

## tgn_wikipedia
GreeDy cap mismatch rows: [0, 2, 4, 9]

- vs qiea: -8.5056 pp; 95% CI [-19.417782425880432, 0.48264347761868415]; W/T/L 3/2/5.
- vs greedy: +1.9319 pp; 95% CI [-14.10917055606842, 22.323626033961773]; W/T/L 3/0/7.
- vs cody: +3.1541 pp; 95% CI [-2.198894675821066, 7.327468626201152]; W/T/L 8/1/1.
- vs random: +3.0277 pp; 95% CI [-0.09199336543679228, 6.193124298006294]; W/T/L 8/0/2.

## tgn_reddit
GreeDy cap mismatch rows: [0, 2, 4, 5, 6, 7]

- vs qiea: -28.5085 pp; 95% CI [-47.64280153717846, -11.869894841685893]; W/T/L 2/0/8.
- vs greedy: -15.3743 pp; 95% CI [-31.59545488539152, -0.054201334714889526]; W/T/L 1/1/8.
- vs cody: +30.3296 pp; 95% CI [18.300233574584126, 41.57042354159057]; W/T/L 10/0/0.
- vs random: +30.7267 pp; 95% CI [18.388117088004947, 42.07992755062877]; W/T/L 10/0/0.

