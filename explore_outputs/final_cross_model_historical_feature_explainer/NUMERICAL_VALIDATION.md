# Numerical qualification

The original Reddit TGN float32 mask uses −1e10. For a wholly padded head, rounding erases changes in query/key logits. The default backward still propagated a score gradient. At width 1,152 the original directional derivative was −0.002677 and the native central differences ranged from 0.000262 to 0.000389. The adapter now uses the native forward unchanged and detaches the constant logits of all-padded heads in the derivative while preserving value gradients. It asserts that the rounded logits agree. The corrected derivative was 0.000377. This shared adapter applies to every derivative-based method and changes no predictor weights or P6 search rules.

| dataset | model | query | max_credit_discrepancy | sampled_credit_MAE | greedy_regret |
| --- | --- | --- | --- | --- | --- |
| reddit | TGAT | 483322 | 4.1061e-07 | 6.2789e-05 | 0 |
| wiki | TGN | 113186 | 1.5318e-15 | 4.2212e-05 | 0 |
| wiki | TGAT | 113186 | 9.9341e-07 | 7.6904e-05 | 0 |
| uci | TGAT | 43007 | 9.9341e-08 | 2.9917e-05 | 0 |
| uci | TGN | 43007 | 2.4286e-17 | 0.00018968 | 0 |
| reddit | TGN | 483322 | 5.5631e-07 | 1.4545e-06 | 0 |

Eight-player development games use three historical groups of 3/3/2 features, independently enumerated permutations and all 256 coalitions. Exact-author parity concerns exhaustive settings. The 8/192 sampled version has finite estimation error. IG completeness at 4/8/16/32 points is in `tables/ig_completeness.csv`. Endpoint discrepancies, all epsilon values, failed gate and repairs are preserved in `tables/gate_*.json` and `logs/`. The original Wikipedia TGN gating script required restoring batch metadata. No confirmation result was used for either repair.
