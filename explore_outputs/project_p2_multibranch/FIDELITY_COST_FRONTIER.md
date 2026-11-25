# Operating points under competing objectives

| dataset | method | nondominated | dominators |
|---|---|---|---|
| reddit | ablation | False | ig |
| reddit | cost_matched_fixed | True | nan |
| reddit | final | True | nan |
| reddit | full | True | nan |
| reddit | gradient | True | nan |
| reddit | greedy6 | True | nan |
| reddit | ig | True | nan |
| reddit | mask_optimizer | False | ablation cost_matched_fixed final full gradient greedy6 ig midpoint p_fixed40 project_p refresh static |
| reddit | midpoint | True | nan |
| reddit | owen | False | ig |
| reddit | owen_search | False | p_fixed40 |
| reddit | p_fixed40 | True | nan |
| reddit | project_p | True | nan |
| reddit | refresh | True | nan |
| reddit | s4 | False | gradient midpoint |
| reddit | static | True | nan |
| wiki | ablation | True | nan |
| wiki | cost_matched_fixed | True | nan |
| wiki | final | True | nan |
| wiki | full | True | nan |
| wiki | gradient | True | nan |
| wiki | greedy6 | True | nan |
| wiki | ig | True | nan |
| wiki | mask_optimizer | False | cost_matched_fixed final full greedy6 p_fixed40 project_p refresh static |
| wiki | midpoint | True | nan |
| wiki | owen | True | nan |
| wiki | owen_search | True | nan |
| wiki | p_fixed40 | True | nan |
| wiki | project_p | True | nan |
| wiki | refresh | True | nan |
| wiki | s4 | True | nan |
| wiki | static | True | nan |

A method dominates only if no worse in common-panel worst error, unseen mean error, minimum suppression and measured warm time, and strictly better on at least one. P2 is nondominated in both aggregate sets. Timing variation and the dimensionality of this frontier make nondominance a modest claim. Owen-guided search or unconditional refresh can produce stronger in-panel masks, and simple feature rankings often transfer better to unseen donors. Equal world count also does not imply equal derivative or CPU cost. [Frontiers by k](tables/pareto.csv)
