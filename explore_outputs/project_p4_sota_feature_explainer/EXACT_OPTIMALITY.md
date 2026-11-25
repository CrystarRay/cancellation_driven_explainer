# Exhaustive fixed-cardinality native games

Eight coordinates give 28 subsets of size two and 70 of size four. Ten coordinates give 120 of size three and 252 of size five. We batched the union of these sets and their complements to recover both keep and remove predictions. The registered panel optimum minimizes mean absolute keep discrepancy over the common three references. Unseen and alternative-risk optima serve retrospective diagnostics. Selection finished before oracle access.

| stage | game | subsets | worlds | elapsed_s |
| --- | --- | --- | --- | --- |
| exact_initial | reddit_519294_0_10 | 372 | 5412 | 3.39029 |
| exact_initial | reddit_519294_0_8 | 98 | 1386 | 0.929831 |
| exact_initial | reddit_525058_0_8 | 98 | 1386 | 0.808083 |
| exact_initial | wiki_128676_11_10 | 372 | 5412 | 8.66818 |
| exact_initial | wiki_128676_11_8 | 98 | 1386 | 2.30959 |
| exact_initial | wiki_129760_11_8 | 98 | 1386 | 4.67979 |
| select | reddit_542350_0_8 | 98 | 1386 | 1.14591 |
| select | reddit_548114_0_8 | 98 | 1386 | 0.844466 |
| select | wiki_133012_11_8 | 98 | 1386 | 4.78044 |
| select | wiki_134096_11_8 | 98 | 1386 | 3.53021 |
| test | reddit_605754_0_8 | 98 | 1386 | 0.84221 |
| test | reddit_611518_0_8 | 98 | 1386 | 1.10682 |
| test | wiki_144936_11_8 | 98 | 1386 | 3.08098 |
| test | wiki_144936_29_8 | 98 | 1386 | 2.69812 |
| test | wiki_144936_47_8 | 98 | 1386 | 4.14194 |
| test | wiki_146020_11_8 | 98 | 1386 | 5.06898 |
| test | wiki_146020_29_8 | 98 | 1386 | 4.35951 |
| test | wiki_146020_47_8 | 98 | 1386 | 5.84743 |

Exact optima, original addresses and masks for every registered risk are in the optimum table. The fitted-variance sampling rule favors nonconstant players. The two independent links per dataset constrain precision. There is no exhaustive 72- or 96-cell claim. [Optima](tables/optima.csv) · [Selected masks and gaps](tables/observations.csv)

[figures/03_optimality.png](figures/03_optimality.png) · [figures/04_exact_frontier.png](figures/04_exact_frontier.png)
