# P6-B · full-scale historical feature explanation benchmark

This retrospective paired study evaluates the frozen explainer on 16 Wikipedia links at three checkpoints and 16 Reddit links at one checkpoint. Each uses both candidate widths and four feature budgets. All 512 registered P6 masks received fresh native keep/remove evaluation. The primary endpoint measures the mean fitting-panel retained-logit discrepancy. Lower error means that the selected historical features better preserve the factual prediction.

**P6 had the lowest observed mean in-panel error among full-coverage methods on Wikipedia. Exact forward greedy was more faithful on Reddit, at much higher cost.** On both datasets P6 used 18 selection worlds and won the registered comparison against adapted author-Owen plus search. On Reddit, P2 generalized better to withheld references. These results support a class presentation about low-budget prediction preservation and its transfer limits.

## Registered result

| dataset | p6 | baseline | difference | lo975 | hi975 | block_lo | block_hi | win_pct | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | 0.26152 | 0.35954 | -0.09802 | -0.16235 | -0.054307 | -0.13213 | -0.067913 | 93.75 | Supported win |
| wiki | 0.02694 | 0.030151 | -0.0032105 | -0.0050246 | -0.0017269 | -0.0044596 | -0.0019613 | 100 | Supported win |

The comparator uses the author feature-Owen function at 8 outer samples and 192 inner samples plus the same objective-matched subset search used for gradient, IG and singleton credits. This comparison evaluates the sparse-selection task and its stated compute regimes. It does not establish a universal attribution leaderboard. Exact greedy supplies a higher-compute control, and eight withheld donors independently test transfer to replacement values.

| dataset | method | panel | unseen | suppression | worlds | grad_rows | back | online_s | settings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | 0.33532 | 0.61054 | 0.39462 | 25.305 | 4.3516 | 2.1172 | 0.39584 | 128 |
| reddit | P4 | 0.42615 | 0.62213 | 0.19472 | 18.953 | 1 | 1 | 0.38248 | 128 |
| reddit | P6 | 0.26152 | 0.65054 | 0.30015 | 18 | 3 | 1 | 0.35304 | 128 |
| reddit | forward | 0.22071 | 0.66688 | 0.30728 | 19673 | 0 | 0 | 72.944 | 128 |
| reddit | wrap_ablation | 0.35277 | 0.60987 | 0.38946 | 886 | 1 | 1 | 3.6364 | 128 |
| reddit | wrap_author8 | 0.35954 | 0.62197 | 0.39308 | 12809 | 1 | 1 | 125.23 | 128 |
| reddit | wrap_ig | 0.35052 | 0.61108 | 0.41086 | 38 | 17 | 5 | 0.53886 | 128 |
| wiki | P2 | 0.028971 | 0.21441 | 0.038079 | 26.453 | 5.5156 | 2.5052 | 2.8897 | 384 |
| wiki | P4 | 0.040759 | 0.20542 | 0.045163 | 18.961 | 1 | 1 | 2.0335 | 384 |
| wiki | P6 | 0.02694 | 0.21403 | 0.039606 | 18 | 3 | 1 | 2.2484 | 384 |
| wiki | forward | 0.027613 | 0.23229 | 0.037199 | 16828 | 0 | 0 | 348.22 | 384 |
| wiki | wrap_ablation | 0.029994 | 0.21371 | 0.03805 | 885.92 | 1 | 1 | 23.382 | 384 |
| wiki | wrap_author8 | 0.030151 | 0.21283 | 0.03745 | 12671 | 1 | 1 | 517.06 | 384 |
| wiki | wrap_ig | 0.030284 | 0.21423 | 0.037523 | 37.922 | 17 | 5 | 7.0803 | 384 |

[Three-reference credit sensitivity](REFERENCE_MIXTURE.md) · [Ranking-only results](ATTRIBUTION_RANKING_RESULTS.md) · [Objective-matched search](OBJECTIVE_MATCHED_SEARCH.md) · [Supported wins and losses](P6_WIN_LOSS_MATRIX.md) · [Fidelity–cost frontier](FIDELITY_COST_FRONTIER.md) · [Prospective check](INDEPENDENT_CONFIRMATION.md) · [Reproduction](REPRODUCE.md)

## Answers to the 25 research questions

**1. P6 versus P2.** reddit -0.07379 [-0.13117, -0.03395], supported win. wiki -0.00203 [-0.00322, -0.00102], supported win.

**2. P6 versus P4.** reddit -0.16463 [-0.22404, -0.11425], supported win. wiki -0.01382 [-0.02968, -0.00435], supported win.

**3. P6 versus full gradient ranking.** reddit -0.40105 [-0.53250, -0.28013], supported win. wiki -0.09846 [-0.14515, -0.06030], supported win.

**4. P6 versus midpoint gradient ranking.** reddit -0.39094 [-0.52498, -0.26901], supported win. wiki -0.09918 [-0.14754, -0.05960], supported win.

**5. P6 versus IG16 ranking.** reddit -0.38681 [-0.52070, -0.26438], supported win. wiki -0.09947 [-0.14805, -0.05993], supported win.

**6. P6 versus IG16 plus search.** reddit -0.08899 [-0.14264, -0.04973], supported win. wiki -0.00334 [-0.00487, -0.00200], supported win.

**7. P6 versus adapted author Owen ranking.** reddit -0.42079 [-0.52295, -0.32270], supported win. wiki -0.09853 [-0.14591, -0.05965], supported win.

**8. P6 versus adapted author Owen plus search.** reddit -0.09802 [-0.15244, -0.05771], supported win. wiki -0.00321 [-0.00475, -0.00188], supported win.

**9. P6 versus exact singleton ranking.** reddit -0.39496 [-0.52069, -0.27999], supported win. wiki -0.10086 [-0.14950, -0.06115], supported win.

**10. P6 versus native forward greedy.** reddit +0.04081 [+0.02180, +0.06386], supported loss. wiki -0.00067 [-0.00410, +0.00243], descriptive win only.

**11. Differentiable masks.** Three projected updates followed by hard top-k had higher native panel error than P6 on both datasets. Hardening raised average worst-panel error on Wikipedia (0.19716 to 0.21229) and reduced it on Reddit (0.83720 to 0.75766). reddit -0.20089 [-0.30178, -0.13010], supported win. wiki -0.10721 [-0.14076, -0.07687], supported win. See the paired relaxed and discrete outcomes in MASK_OPTIMIZATION.md.

**12. Lowest panel error.** wiki P6 (0.02694), reddit forward (0.22071).

**13. Lowest unseen mean error.** wiki P4 (0.20542), reddit wrap_gradient (0.60907).

**14. Highest signed suppression.** wiki author8 (0.073217), reddit wrap_ig64 (0.41102).

**15. Lowest latency.** Lowest full-cohort mean online service time was wiki panel_gradient (0.81062), reddit panel_gradient (0.12478). The lowest observed cold first-response times at d=576 and k=4 were reddit wrap_panel_midpoint (11.21 s), wiki wrap_panel_midpoint (21.49 s). These are one-case measurements on a shared machine.

**16. Frontier methods.** wiki selection track: IG3_exchange, P4, P6, wrap_panel_gradient. reddit selection track: P2, P6, forward, perm_guided, wrap_gradient, wrap_ig64, wrap_panel_author8, wrap_panel_gradient, wrap_panel_ig, wrap_panel_midpoint.

**17. Large width.** reddit P6 0.39909, author + search 0.54928, difference -0.15019 [-0.21261, -0.09403]; wiki P6 0.03658, author + search 0.04208, difference -0.00550 [-0.00812, -0.00312].

**18. Extra information and budget.** P6 spends 18 selection worlds and one reverse call across three differentiated references. The common ranking wrappers spend their full acquisition plus the identical search procedure. The 32-world bracket includes strong ordinary searches. Equality of forward counts alone does not establish equal derivative work, and this study cannot isolate all internal algorithmic causes.

**19. Full Owen cost.** The measured 8/192 adapter costs wiki 12,650 native worlds and 512.7 selection seconds on average, reddit 12,787 native worlds and 124.3 selection seconds on average. The 550/96 per-context attempt cap was 32,768. Unfinished runs give a lower bound on required work.

**20. Published-method comparability.** The supported host example reproduces the original API. Exact-game and common-protocol results compare a pinned author-solver adaptation with frozen structural/time inputs. The independent permutation estimator and common search wrapper carry separate labels.

**21. Supported advantages.** P6 reduced in-panel error and total service cost relative to the registered author-guided search on both datasets. It also reduced in-panel error versus P2, P4, gradient-guided, IG-guided and singleton-guided search. On Wikipedia, P6 had lower unseen error than forward greedy. The separate paired tables quantify uncertainty for these secondary endpoints.

**22. Supported disadvantages.** wiki unseen losses against P4. reddit unseen losses against IG3_exchange, P2, wrap_ablation, wrap_gradient, wrap_ig, wrap_ig64, wrap_midpoint, wrap_panel_ablation, wrap_panel_author8, wrap_panel_gradient, wrap_panel_ig, wrap_panel_midpoint, wrap_perm1, wrap_perm2, wrap_perm4. On Reddit, P6 also had lower predicted-class suppression than P2 and the principal author-guided search comparator.

**23. Majority.** wiki: 13 of 15 registered panel comparisons support P6 at the specified rule. reddit: 14 of 15 registered panel comparisons support P6 at the specified rule. These exploratory pair counts weight related methods equally.

**24. Class-project contribution.** The project demonstrates original-coordinate explanations, fair attribution-plus-search controls, execution through two native temporal architectures, and exact intervention verification. The retrospective and prospective evidence supports presenting scoped performance and reference tradeoffs.

**25. Main limitation.** Strong fitting-panel retention can coexist with poor transfer to other plausible donor values. Full-width Owen has sampling uncertainty, and the original protocol has 16 dependent chronological links per dataset. Additional independent graph histories and donor distributions would most directly test external validity.
