# Native intervention and derivative qualification

The frozen checkpoint files matched their recorded SHA-256 hashes. Wikipedia uses repaired-mask float64, last-message memory semantics, native 200-event batching and chronological replay. Reddit runs its pretrained TGAT at its qualified native float32 precision. Full keep, empty keep, native factual logits, batched versus serial masks and independent historical replay were tested before comparisons.

| dataset | query | cold_error | serial | batch | parity | factual_error | fd_error | world_s | gradient_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | 127592 | 0 | 0.0437801 | 0.02187 | 7.10543e-15 | 8.88178e-16 | 3.79542e-10 | 0.00653577 | 0.0128872 |
| reddit | 513530 | 1.90735e-06 | 0.0153572 | 0.00541447 | 1.19209e-06 | 1.66893e-06 | 0.00014921 | 0.00285971 | 0.00535167 |

Independent final API removal checks had absolute logit discrepancies of 6.66e−16 on Wikipedia and 1.79e−7 on Reddit. All final subsets were checked for exact cardinality and replay scores, and every withheld vector differed from every fitting vector at eligible coordinates. IG completeness residuals below are maximum absolute deviations between the summed credits and the factual-to-reference logit difference.

| dataset | completeness |
| --- | --- |
| reddit | 0.00189389 |
| wiki | 0.000224892 |

[CHECKPOINT_MANIFEST.json](CHECKPOINT_MANIFEST.json) · [tables/qualification.json](tables/qualification.json) · [tables/ig_validation.csv](tables/ig_validation.csv)
