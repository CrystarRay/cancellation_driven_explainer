# Method provenance and intervention semantics

The authors' Shapley explainer values historical events and their subordinate structure, time and feature players. A host-level example ran at native Wikipedia TGAT on commit `0d9bbb0236ac19cb3ba2541f6745f074d45ddf1d` with its existing checkpoint, query (2, 8229, 77), sample cap 12 and 174 returned records. Reproducing this call establishes executable original-host behavior. No paper leaderboard score was reconstructed. [Original paper](https://arxiv.org/abs/2604.24078) · [Author repository](https://github.com/ds-jrg/TGNNSHAP) · [Recorded host response](tables/original_shap.json)

The common-game adapter loads the exact upstream feature function and KernelSHAP wrapper from commit `509fdbff363c1023dc6ce54d43f97db0d4a20ac1`, hash `b2abffd90fa8dd52be2d26f7211f80b5a0e44243da60715fa8b2837d77f1ed89`. It changes the valuation and sampling limits to serve the frozen native predictors. Fixed topology, fixed time, fitting-mean feature replacement and the registered historical raw coordinates define this benchmark. Event groups order the restoration of coordinates. Features outside the universe and the two bookkeeping players are fixed and receive zero credit. Canonical caching compares whole eligible native histories at one reference; a reference-equal coordinate can generate a repeated physical world. SHAP uses identity-link unregularized local regression. The native author's benchmark and the adapted sparse-subset benchmark have different prediction hosts and interventions. [Adapter](source/owen_b.py) · [Owen qualification](OWEN_QUALIFICATION.md)

| Method | Credit or selection target | P6-B implementation |
|---|---|---|
| Feature Owen | Expected feature marginal over event-block and within-event orders | Pinned author algorithm with native valuation, limited outer and inner samples |
| Permutation Owen | Same fixed-game expected marginal | Independent chronological-input evaluator with random event blocks and within-block orders, complete paths |
| KernelSHAP | Flat-game Shapley credit | Pinned SHAP identity link, 160 draws, `l1_reg=False`, fitting mean |
| IG | Path-integrated logit derivative times original contrast | Gauss–Legendre straight path with 16 nodes, supplementary 64-node sensitivity |
| Full or midpoint gradient | Local logit slope times feature contrast | Historical raw gradients at factual or halfway history, fitting mean |
| Singleton ablation | Exact finite replacement on factual background | All d native original-coordinate replacements |
| Differentiable mask | Discrete sparse set proposed by relaxed optimization | Released P2 projected three-step implementation and exact hardening |
| Forward/backward greedy | Greedy improvement in three-reference mean discrepancy | Exact objective comparison over all legal next edits, fixed limits |
| P2, P4, P6 and ordinary exchange | Sparse subset search | Archived method selection with fresh native verification |
| Random, recency, structural | Sanity rankings | Fixed seeded ordering, timestamp or structural-path count |
| Common search | Minimize three-reference sparse retention | Frozen search4.BASE, fixed initializer credits then the same factual-gradient exchange proposals |

The primary search comparison uses the released wrapper on author credits. Separate controls include fitting-mean permutation credit rankings, their common wrappers, and the earlier three-reference permutation-slope variant. Gradient-based and Shapley credit acquisition is charged before subset search. The sparse-selection objective does not identify which attribution signal is closest to its own axiomatic target. [Integrated Gradients paper](https://proceedings.mlr.press/v70/sundararajan17a.html) · [KernelSHAP paper](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
