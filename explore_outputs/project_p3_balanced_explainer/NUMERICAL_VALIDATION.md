# Native numerical qualification

Checked all-kept and all-replaced endpoints, centered directional derivatives, batched versus scalar worlds and cached versus independent native execution. Wikipedia uses repaired-mask float64 TGN and native 200-event batches. Reddit TGAT uses native float32 with float64 bookkeeping. Every saved subset has exactly k unique addresses and its mean error was independently recalculated from raw logits.

| dataset | factual_error | fd_error | batch_diff | native_parity |
|---|---|---|---|---|
| wiki | 1.2434e-14 | 4.3834e-11 | 2.6645e-15 | 9.77e-15 |
| reddit | 0 | 2.4486e-05 | 9.5367e-07 | 0 |

All four checkpoint SHA-256 hashes matched. Fresh confirmation examples reproduced the frozen selector with independent native removal residuals of 1.78e−15 on Wikipedia and 9.54e−7 on Reddit. [Model hashes](tables/checkpoint_verification.json) · [Software](locks/software.json)
