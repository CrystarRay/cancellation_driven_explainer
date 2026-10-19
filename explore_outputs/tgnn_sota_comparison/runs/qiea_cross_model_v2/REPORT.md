# Native counterfactual cross-model search extension

v2 changes surrogate budget allocation by deletion cardinality; all native models and baseline results are shared with v1. Only deletion on CF-existing positives. Fidelity = 100*(p_full-p_deleted), probability percentage points; higher is better.

Both versions and both cohorts are reported. v2 was motivated by development failures and early budget exhaustion before v1 confirmation comparisons were read. Multiple versions are evaluated on the same fixed confirmation sample; do not select the best by this table and call it an untouched confirmation result. No targets were replaced or redrawn.

## development (10 fixed queries per cell)

| Dataset | Model | Ours v2 | Ours corrected v1 | QIEA | GreeDy | CoDy adapter | Random |
|---|---|---:|---:|---:|---:|---:|---:|
| wikipedia | TGAT | 44.3070 | 44.3070 | 39.1358 | 39.3297 | 29.1384 | 23.5120 |
| reddit | TGAT | 90.2248 | 80.6773 | 89.1714 | 80.1434 | 19.0787 | 23.3225 |
| wikipedia | TGN | 29.6477 | 37.3861 | 40.2200 | 28.4313 | 27.8839 | 20.0615 |
| reddit | TGN | 53.1104 | 45.8233 | 76.0457 | 67.5254 | 3.2882 | 6.5741 |

All four cells beat all four baselines in mean: **False**.

- tgat_wikipedia: GreeDy original-round cap differs on rows [].
  - vs corrected: +0.0000 pp, 95% query-bootstrap CI [0.0, 0.0], W/T/L 0/10/0.
  - vs qiea: +5.1712 pp, 95% query-bootstrap CI [0.12862213701009795, 14.911210834980011], W/T/L 4/6/0.
  - vs greedy: +4.9774 pp, 95% query-bootstrap CI [0.0, 14.892421960830688], W/T/L 3/7/0.
  - vs cody: +15.1686 pp, 95% query-bootstrap CI [5.341986976447516, 27.04158955911407], W/T/L 7/3/0.
  - vs random: +20.7950 pp, 95% query-bootstrap CI [6.722777233517263, 38.32503034587717], W/T/L 10/0/0.
- tgat_reddit: GreeDy original-round cap differs on rows [1, 2, 6, 9].
  - vs corrected: +9.5475 pp, 95% query-bootstrap CI [-0.035562500124797225, 28.125270528224064], W/T/L 6/3/1.
  - vs qiea: +1.0534 pp, 95% query-bootstrap CI [-0.06606684756297905, 3.202286075302254], W/T/L 8/1/1.
  - vs greedy: +10.0814 pp, 95% query-bootstrap CI [0.017838794919953216, 30.013899165467592], W/T/L 8/0/2.
  - vs cody: +71.1461 pp, 95% query-bootstrap CI [56.017936346061106, 86.43727838835184], W/T/L 10/0/0.
  - vs random: +66.9022 pp, 95% query-bootstrap CI [49.77264903483956, 83.534065814536], W/T/L 10/0/0.
- tgn_wikipedia: GreeDy original-round cap differs on rows [3, 5, 6, 7, 9].
  - vs corrected: -7.7383 pp, 95% query-bootstrap CI [-24.92533005774021, 1.7103713750839233], W/T/L 1/8/1.
  - vs qiea: -10.5723 pp, 95% query-bootstrap CI [-31.11990336328745, 4.576603755354859], W/T/L 2/4/4.
  - vs greedy: +1.2165 pp, 95% query-bootstrap CI [-9.36586358398199, 12.393050715327263], W/T/L 3/2/5.
  - vs cody: +1.7638 pp, 95% query-bootstrap CI [-12.674530521035194, 15.434070229530334], W/T/L 4/3/3.
  - vs random: +9.5863 pp, 95% query-bootstrap CI [1.8450104147195816, 18.42601776123047], W/T/L 9/0/1.
- tgn_reddit: GreeDy original-round cap differs on rows [0, 1, 3, 6, 7, 8].
  - vs corrected: +7.2871 pp, 95% query-bootstrap CI [-2.431307453662157, 24.209449421614405], W/T/L 4/1/5.
  - vs qiea: -22.9353 pp, 95% query-bootstrap CI [-39.973867383785546, -8.342379759997138], W/T/L 1/0/9.
  - vs greedy: -14.4150 pp, 95% query-bootstrap CI [-29.781676501967013, -3.1671686787158255], W/T/L 0/0/10.
  - vs cody: +49.8222 pp, 95% query-bootstrap CI [32.26188315451145, 66.28699318319559], W/T/L 10/0/0.
  - vs random: +46.5363 pp, 95% query-bootstrap CI [29.333784636110067, 62.83922376111149], W/T/L 10/0/0.

## confirmation (10 fixed queries per cell)

| Dataset | Model | Ours v2 | Ours corrected v1 | QIEA | GreeDy | CoDy adapter | Random |
|---|---|---:|---:|---:|---:|---:|---:|
| wikipedia | TGAT | 22.5676 | 22.5676 | 30.8664 | 23.6275 | 14.4890 | 17.9550 |
| reddit | TGAT | 74.1013 | 73.9931 | 72.8515 | 72.3590 | 22.4485 | 14.9865 |
| wikipedia | TGN | 36.3578 | 33.9989 | 42.5045 | 32.0670 | 30.8448 | 30.9712 |
| reddit | TGN | 45.1815 | 41.1114 | 69.6199 | 56.4857 | 10.7818 | 10.3847 |

All four cells beat all four baselines in mean: **False**.

- tgat_wikipedia: GreeDy original-round cap differs on rows [0, 3, 5, 6].
  - vs corrected: +0.0000 pp, 95% query-bootstrap CI [0.0, 0.0], W/T/L 0/10/0.
  - vs qiea: -8.2987 pp, 95% query-bootstrap CI [-24.99289207160473, 0.07994204759597778], W/T/L 2/7/1.
  - vs greedy: -1.0598 pp, 95% query-bootstrap CI [-2.4462774919811636, -0.10403573513031006], W/T/L 1/5/4.
  - vs cody: +8.0786 pp, 95% query-bootstrap CI [0.8282266557216644, 17.030365578830242], W/T/L 6/4/0.
  - vs random: +4.6126 pp, 95% query-bootstrap CI [0.7977631348185241, 10.083460197085511], W/T/L 10/0/0.
- tgat_reddit: GreeDy original-round cap differs on rows [1, 3, 7].
  - vs corrected: +0.1082 pp, 95% query-bootstrap CI [-0.013808231014991179, 0.3367331294466566], W/T/L 4/5/1.
  - vs qiea: +1.2498 pp, 95% query-bootstrap CI [-0.0012348506425041705, 3.71402865420896], W/T/L 6/3/1.
  - vs greedy: +1.7423 pp, 95% query-bootstrap CI [0.002461832600602066, 4.5793375086741435], W/T/L 7/2/1.
  - vs cody: +51.6527 pp, 95% query-bootstrap CI [28.07573390336256, 74.83773758726599], W/T/L 10/0/0.
  - vs random: +59.1147 pp, 95% query-bootstrap CI [37.09377771825166, 79.96489025180925], W/T/L 10/0/0.
- tgn_wikipedia: GreeDy original-round cap differs on rows [0, 2, 4, 9].
  - vs corrected: +2.3589 pp, 95% query-bootstrap CI [-2.2293922305107117, 9.305950999259949], W/T/L 1/8/1.
  - vs qiea: -6.1467 pp, 95% query-bootstrap CI [-16.19769809395075, 1.3122102916240692], W/T/L 3/2/5.
  - vs greedy: +4.2907 pp, 95% query-bootstrap CI [-7.101411379873752, 22.390176542103287], W/T/L 3/0/7.
  - vs cody: +5.5130 pp, 95% query-bootstrap CI [-2.003126885741949, 14.47077124565839], W/T/L 8/1/1.
  - vs random: +5.3866 pp, 95% query-bootstrap CI [-1.4417754523456097, 13.868473477661608], W/T/L 8/0/2.
- tgn_reddit: GreeDy original-round cap differs on rows [0, 2, 4, 5, 6, 7].
  - vs corrected: +4.0701 pp, 95% query-bootstrap CI [-2.0534471943974495, 15.20418107509613], W/T/L 1/3/6.
  - vs qiea: -24.4384 pp, 95% query-bootstrap CI [-42.47215241752565, -9.848822153173392], W/T/L 1/0/9.
  - vs greedy: -11.3041 pp, 95% query-bootstrap CI [-23.68997679045424, 0.8031621687114077], W/T/L 1/1/8.
  - vs cody: +34.3998 pp, 95% query-bootstrap CI [22.765644734725356, 44.74671654030681], W/T/L 9/1/0.
  - vs random: +34.7968 pp, 95% query-bootstrap CI [22.845066972076893, 45.046300791203976], W/T/L 9/0/1.

## Audit and boundaries

Fresh-model native replay PASS: 80 v2 explanations; max probability error 0.0.
All v2 cases reach every deletion cardinality within the original 50k initial surrogate-set budget. Full native selection queries remain <=500 including empty/singletons; native correction allows <=60k total unique surrogate sets. Additional partial model computations mean this is not an equal-FLOP/time comparison with QIEA500 iterations.
TGN uses QIEA native checkpoint memory with updates disabled; no memory-trajectory replay. Native batch-coupled attention semantics retained. CoDy is official search plus QIEA candidate/cap adapter. Random is a best-of-500 control, not a SOTA explainer.
Native GreeDy retains rounded budgets; comparisons are not strictly equal-cap on flagged cases. No cross-model mechanism ablation at matched native-query budgets was added. No stable superiority or verified novelty claim.

