# Independent comparison

Every method uses identical eligible addresses, k and verification references. Project P is measured-residual exchange. P2 is its frozen conditional-refresh successor. Greedy6, static and always-refresh use the existing native selection implementations. Gradient, midpoint, 16-node IG and exact singleton ablation rank absolute feature scores. Temporal Owen uses the qualified author-solver adapter with outer budget 550 and inner budget 96. Its marginal credits are evaluated here as a subset-ranking heuristic. This benchmark does not reproduce its entire published protocol.

| dataset | method | in_mean | out_mean | out_tail | suppression | attain | worlds | backwards | warm_s |
|---|---|---|---|---|---|---|---|---|---|
| reddit | P2 | 0.013033 | 0.063796 | 0.15338 | 0.055845 | 0.23214 | 26.339 | 2.625 | 0.076721 |
| reddit | P3 | 0.03666 | 0.079798 | 0.17879 | 0.083387 | 0.625 | 40 | 1 | 0.087572 |
| reddit | ablation | 0.05287 | 0.063534 | 0.14851 | 0.041365 | 0.21429 | 72 | 0 | 0.084257 |
| reddit | gradient | 0.054269 | 0.066912 | 0.1553 | 0.037548 | 0.17857 | 1 | 1 | 0.027864 |
| reddit | greedy6 | 0.025921 | 0.07566 | 0.18024 | 0.056137 | 0.19643 | 22 | 1 | 0.054088 |
| reddit | ig | 0.053076 | 0.063635 | 0.15022 | 0.040608 | 0.17857 | 16 | 4 | 0.068682 |
| reddit | mask_original | 0.10286 | 0.11146 | 0.21742 | 0.060222 | 0.39286 | 28 | 4 | 0.093402 |
| reddit | matched_policy | 0.045436 | 0.087056 | 0.19126 | 0.089217 | 1 | 40 | 1 | 0.084058 |
| reddit | midpoint | 0.056058 | 0.06562 | 0.15216 | 0.035324 | 0.16071 | 1 | 1 | 0.027532 |
| reddit | owen | 0.053386 | 0.063307 | 0.14757 | 0.040654 | 0.21429 | 1160 | 0 | 1.1109 |
| reddit | project_p | 0.016732 | 0.065292 | 0.16411 | 0.055531 | 0.23214 | 22 | 1 | 0.058855 |
| reddit | refresh | 0.015073 | 0.063035 | 0.15618 | 0.055817 | 0.23214 | 28 | 3 | 0.081909 |
| reddit | static | 0.019714 | 0.069805 | 0.17138 | 0.062604 | 0.25 | 22 | 1 | 0.061298 |
| wiki | P2 | 0.0029757 | 0.046396 | 0.16314 | -0.0028909 | 0.28571 | 22.054 | 2.1012 | 0.24846 |
| wiki | P3 | 0.02783 | 0.055056 | 0.17789 | 0.023591 | 0.41667 | 39.893 | 1 | 0.29422 |
| wiki | ablation | 0.011694 | 0.045833 | 0.16369 | -0.0048131 | 0.27976 | 72 | 0 | 0.348 |
| wiki | gradient | 0.01176 | 0.045752 | 0.16316 | -0.0047054 | 0.27976 | 1 | 1 | 0.1104 |
| wiki | greedy6 | 0.0043161 | 0.04888 | 0.17315 | -0.0026067 | 0.30357 | 22 | 1 | 0.20587 |
| wiki | ig | 0.011565 | 0.045845 | 0.16352 | -0.0050802 | 0.27976 | 16 | 4 | 0.29306 |
| wiki | mask_original | 0.018012 | 0.063019 | 0.20485 | -0.0027876 | 0.33929 | 28 | 4 | 0.35113 |
| wiki | matched_policy | 0.033999 | 0.055679 | 0.17586 | 0.029424 | 0.69048 | 39.893 | 1 | 0.29605 |
| wiki | midpoint | 0.011698 | 0.046156 | 0.16423 | -0.0051877 | 0.27976 | 1 | 1 | 0.10961 |
| wiki | owen | 0.011644 | 0.045383 | 0.16167 | -0.0051912 | 0.27976 | 1160 | 0 | 4.4611 |
| wiki | project_p | 0.003638 | 0.047053 | 0.16602 | -0.0029158 | 0.28571 | 22 | 1 | 0.21846 |
| wiki | refresh | 0.0036197 | 0.046322 | 0.16298 | -0.0030013 | 0.29167 | 28 | 3 | 0.31693 |
| wiki | static | 0.0043564 | 0.048811 | 0.17117 | -0.0026631 | 0.29762 | 22 | 1 | 0.21515 |

[Full metrics, including absolute removal](tables/test_summary.csv) · [Per-seed results](tables/test_by_seed.csv) · [Exact equal-compute comparisons](tables/realized_equal_compute.csv)
