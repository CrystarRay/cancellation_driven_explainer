# Retention, removal and signed attribution

One fixed set per target, seed and k was locked before the seven final verification worlds. Keeping and removing a feature group are separate operations. A negative signed removal means replacement increased the target logit.

| split | method | worst | meanref | removal | absolute | probability | unseen |
|---|---|---|---|---|---|---|---|
| reddit | anchored | 0.00979585 | 0.00680972 | 0.0317796 | 0.0352631 | 0.00125377 | 0.0456661 |
| reddit | gradient_rank | 0.0641867 | 0.0108034 | 0.0274283 | 0.0380148 | 0.000452199 | 0.0361645 |
| reddit | greedy6 | 0.0180687 | 0.00925474 | 0.03528 | 0.0407192 | 0.00171705 | 0.0550823 |
| reddit | owen_rank | 0.0648067 | 0.00999435 | 0.0301684 | 0.0406169 | 0.000658117 | 0.0379655 |
| reddit | owen_search | 0.00914868 | 0.00473202 | 0.0368428 | 0.0405853 | 0.00148412 | 0.0527862 |
| reddit | s4 | 0.105955 | 0.0639689 | 0.0720715 | 0.100573 | 0.00345482 | 0.0786719 |
| test | anchored | 0.000936316 | 0.000872008 | -0.00934699 | 0.0151409 | -0.000390381 | 0.00029658 |
| test | gradient_rank | 0.00302081 | 0.00253393 | -0.00829033 | 0.0140553 | -0.000350323 | 0.000977678 |
| test | greedy6 | 0.00168312 | 0.00154807 | -0.00887852 | 0.0144821 | -0.000387383 | 0.000388111 |
| test | owen_rank | 0.00335008 | 0.00312903 | -0.00813566 | 0.0134911 | -0.000338018 | 0.00121596 |
| test | owen_search | 0.00115159 | 0.00109002 | -0.00934037 | 0.0149244 | -0.000392475 | 0.000298042 |
| test | s4 | 0.0100246 | 0.0086616 | -0.0129983 | 0.0240803 | -0.000663565 | 0.00438344 |

The removal-oriented S4 comparator produced greater absolute removal on average. Retention optimization can exploit cancellation and weak signal. Signed estimates describe derivatives at the factual values. Among selected material singleton replacements (absolute change above 1e−7), direction agreed on 2110/2114 Wikipedia entries and 480/480 Reddit entries. These repeated coordinates across budgets are descriptive observations. Mean selected-coordinate signed-estimate absolute error was 0.000298 and 0.000857 logits respectively. No joint additivity assumption is needed for the reported final native masks.

## Feature budget

| split | k | worst | meanref | absolute | unseen |
|---|---|---|---|---|---|
| reddit | 4 | 0.0199836 | 0.0145933 | 0.0286831 | 0.0760591 |
| reddit | 8 | 0.00937825 | 0.00870812 | 0.0294023 | 0.0720632 |
| reddit | 16 | 0.00870845 | 0.00323851 | 0.0422306 | 0.0304419 |
| reddit | 32 | 0.00111312 | 0.000698946 | 0.0407365 | 0.00410033 |
| test | 4 | 0.0028669 | 0.00279265 | 0.0136797 | 0.000682254 |
| test | 8 | 0.000696548 | 0.00059932 | 0.0161842 | 0.000416933 |
| test | 16 | 0.000159514 | 7.85155e-05 | 0.015134 | 8.6123e-05 |
| test | 32 | 2.23058e-05 | 1.75435e-05 | 0.0155656 | 1.00817e-06 |

[Individual native results](tables/all_results.csv) · [Original addresses and exact singleton effects](tables/feature_selections.csv) · [Overlap with other selections](tables/overlap.csv)
