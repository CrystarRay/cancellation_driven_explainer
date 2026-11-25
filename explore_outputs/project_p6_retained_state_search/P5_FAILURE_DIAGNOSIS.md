# Why the fitting-bank start can lose at large width

P4 uses a factual derivative and optimizes a linearized omitted-feature risk over the fitting bank. The omitted complement grows at fixed k. The generator therefore scores candidate sets around a history increasingly distant from the retained history. P4 also uses a wider fitting objective than the three-reference native evaluation. The comparison supports both reference-specific local linearization and native anchoring; it does not identify one exclusive cause.

| dataset | method | initial |
|---|---|---|
| reddit | bank | 0.31997 |
| reddit | empty_target | 0.20922 |
| reddit | magnitude | 0.3701 |
| reddit | signed | 0.27259 |
| reddit | signed_greedy | 0.19369 |
| wiki | bank | 0.14819 |
| wiki | empty_target | 0.09456 |
| wiki | magnitude | 0.13372 |
| wiki | signed | 0.11603 |
| wiki | signed_greedy | 0.10991 |

These are native losses of individual starting masks before any search. The measurement uses fresh replay of previously enrolled development histories. P2 and P4 also evaluate an alternate magnitude set. [Factual and retained swap predictions](SEARCH_FAILURE_DIAGNOSIS.md)

[Figure 2](figures/02.png) · [Figure 4](figures/04.png)
