# Reference-local historical feature search at large candidate widths

P6 reduced independently measured three-reference sparse retention error on both frozen models. At 1,152 candidates its mean error was 0.03658 versus 0.04008 for P2 on Wikipedia, and 0.39909 versus 0.51335 on Reddit. All comparisons used the same event-feature addresses. The price on Reddit was higher unseen-reference error and weaker predicted-class suppression. The project establishes a panel-sufficiency contribution with a bounded native search budget.

| dataset | method | initial | panel | worst | unseen | tail | suppression | absolute | worlds | back | grad_rows | selection_s | end_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | IG3_exchange | 0.51168 | 0.39988 | 0.72023 | 0.62591 | 1.3026 | 0.25617 | 0.40543 | 18 | 1 | 3 | 0.051175 | 0.14034 |
| reddit | P2 | 0.41625 | 0.33532 | 0.58179 | 0.61054 | 1.2779 | 0.39462 | 0.52031 | 25.305 | 2.1172 | 4.3516 | 0.068448 | 0.15761 |
| reddit | P4 | 0.5806 | 0.42615 | 0.78474 | 0.62213 | 1.3112 | 0.19472 | 0.37232 | 18.953 | 1 | 1 | 0.067619 | 0.15678 |
| reddit | P6 | 0.3626 | 0.26152 | 0.44824 | 0.65054 | 1.3422 | 0.30015 | 0.44169 | 18 | 1 | 3 | 0.056533 | 0.14569 |
| reddit | ordinary | 0.56299 | 0.4178 | 0.75914 | 0.63576 | 1.3251 | 0.20089 | 0.37485 | 19 | 1 | 1 | 0.048066 | 0.13723 |
| wiki | IG3_exchange | 0.051797 | 0.029965 | 0.060294 | 0.21161 | 0.54334 | 0.039108 | 0.224 | 18 | 1 | 3 | 0.31199 | 1.1391 |
| wiki | P2 | 0.053903 | 0.028971 | 0.059191 | 0.21441 | 0.54835 | 0.038079 | 0.22239 | 26.453 | 2.5052 | 5.5156 | 0.50169 | 1.3288 |
| wiki | P4 | 0.083415 | 0.040759 | 0.083791 | 0.20542 | 0.53373 | 0.045163 | 0.21394 | 18.961 | 1 | 1 | 0.29253 | 1.1197 |
| wiki | P6 | 0.048341 | 0.02694 | 0.051954 | 0.21403 | 0.5443 | 0.039606 | 0.22251 | 18 | 1 | 3 | 0.31518 | 1.1423 |
| wiki | ordinary | 0.05407 | 0.030917 | 0.062414 | 0.21347 | 0.54884 | 0.038914 | 0.2238 | 18.953 | 1 | 1 | 0.2751 | 1.1022 |

| dataset | method | metric | n | cases | p6 | baseline | diff | lo | hi | block_lo | block_hi | lower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | IG3_exchange | panel | 16 | 128 | 0.26152 | 0.39988 | -0.13835 | -0.20013 | -0.089098 | -0.19137 | -0.091284 | 0.9375 |
| reddit | IG3_exchange | unseen | 16 | 128 | 0.65054 | 0.62591 | 0.024625 | 0.000658 | 0.048197 | 0.0048614 | 0.044388 | 0.3125 |
| reddit | P2 | panel | 16 | 128 | 0.26152 | 0.33532 | -0.073794 | -0.13132 | -0.033623 | -0.11831 | -0.037506 | 0.9375 |
| reddit | P2 | unseen | 16 | 128 | 0.65054 | 0.61054 | 0.039997 | 0.0095667 | 0.069813 | 0.0087462 | 0.071247 | 0.3125 |
| reddit | ordinary | panel | 16 | 128 | 0.26152 | 0.4178 | -0.15628 | -0.22742 | -0.10001 | -0.22699 | -0.093304 | 1 |
| reddit | ordinary | unseen | 16 | 128 | 0.65054 | 0.63576 | 0.014774 | -0.019182 | 0.050724 | -0.015729 | 0.045277 | 0.4375 |
| wiki | IG3_exchange | panel | 16 | 384 | 0.02694 | 0.029965 | -0.0030248 | -0.0052848 | -0.0010837 | -0.0050247 | -0.001025 | 0.8125 |
| wiki | IG3_exchange | unseen | 16 | 384 | 0.21403 | 0.21161 | 0.0024156 | -0.0010516 | 0.006766 | -0.00036518 | 0.0058466 | 0.4375 |
| wiki | P2 | panel | 16 | 384 | 0.02694 | 0.028971 | -0.0020311 | -0.003193 | -0.0010095 | -0.0025464 | -0.0014883 | 0.8125 |
| wiki | P2 | unseen | 16 | 384 | 0.21403 | 0.21441 | -0.00037978 | -0.0043379 | 0.0031662 | -0.0028217 | 0.0020622 | 0.6875 |
| wiki | ordinary | panel | 16 | 384 | 0.02694 | 0.030917 | -0.0039766 | -0.0061168 | -0.0020237 | -0.0061376 | -0.0018157 | 0.8125 |
| wiki | ordinary | unseen | 16 | 384 | 0.21403 | 0.21347 | 0.00055379 | -0.0023402 | 0.004262 | -0.001826 | 0.0043547 | 0.5 |

Sixteen fresh links in each dataset, four frozen checkpoints, two candidate widths and four feature budgets produced 512 independent-cohort P6 explanations. The unit for uncertainty is the link. P6 used 18 selection worlds, including three differentiated rows in one backward call, and 22 separate verification worlds. P2 used more native work. Ordinary exchange used less derivative work and less time. Compared with IG3 exchange, native resource counts match exactly. Times include preparation under the shared cache policy. [Independent confirmation](INDEPENDENT_CONFIRMATION.md) · [Compute and cold workloads](COMPUTE_COST.md)

## Algorithm and development

The frozen method runs the all-replaced history separately for each of the fitting mean and two empirical donors. The same batched native call yields the three logits and their three input derivatives. For reference b define c[b,i] = grad_i f(x_b(empty)) times (x_i−b_i), and t[b] = y−f(x_b(empty)). Start at the k largest absolute fitting-mean credits. Apply at most 12 surrogate one-swaps to reduce the maximum absolute linear residual over the three references. The final native objective averages absolute residuals. Every measured candidate competes under that mean objective.

The combination study supported coordinated exchanges. A single-start revision reallocated one evaluation to a later exchange. Backward elimination on separate pruning links found no further acceptable simplification. [Algorithm and pseudocode](ALGORITHM.md) · [Method development](METHOD_REFINEMENT.md) · [Pruning](PRUNING_RESULTS.md)

## Research questions

1. **Why does the P4 initializer deteriorate?** P4’s factual linear estimate extrapolates over an increasingly large replaced complement. Its bank-ranked starting masks had larger native panel error than the three-reference baseline-local starts. Reference objective mismatch is another contributing possibility.

2. **Does initialization improve final search?** Yes for panel fidelity. At confirmation the mean best tested initial error fell from 0.0541 to 0.0483 on Wikipedia and from 0.5630 to 0.3626 on Reddit relative to ordinary exchange. Final panel errors also fell.

3. **How inaccurate are factual swap forecasts?** At width 1,152 on held-out development swaps, factual slopes had mean logit MAE 0.01218 on Wikipedia and 0.02549 on Reddit. Exact current-mask gradients reduced these to 0.00396 and 0.00733.

4. **Does retained calibration improve ranking?** Yes in the sampled neighborhoods. Current slopes achieved mean rank correlations 0.974 and 0.902 versus 0.947 and 0.760 for anchored factual slopes on Wikipedia and Reddit.

5. **Can secants replace derivative information?** A low-cost per-reference secant reduced proposal error, but did not reliably match the resulting native selection quality of the best calibrated method. It was omitted.

6. **Does calibration improve out-of-panel fidelity?** The measured multi-reference intercept improved unseen error relative to the same frozen architecture with its intercept removed. P6 still transferred worse than P2 on Reddit.

7. **When is refresh worthwhile?** Always-refresh improved development fidelity versus no refresh but required up to three backwards. Conditional rules gave mixed tradeoffs. Measuring all three baseline slopes once was the stronger one-backward operating point.

8. **Does a trust region avoid wasted evaluations?** The trust-region rule gave mixed gains and lost to fixed bounded double proposals on branch development. It did not earn a place in P6.

9. **Does a portfolio escape local minima?** Portfolio and beam search sometimes improved a case but used scarce replay slots on alternate starts. Their average development performance did not displace the single calibrated start. Exact small games left little room.

10. **Do double moves help?** Yes on the selection cohort. The calibrated double-swap combination improved mean panel loss over the single-swap version on both datasets. Dropping double moves breached the pruning tolerance on Reddit.

11. **Which initializer is strongest?** The best within-budget initializer used the exact logit and derivative of each empty-keep reference, followed by signed linear balancing. It produced a single set before native search.

12. **Which proposals use the budget well?** Under the tested ceiling, keeping per-reference measured residuals and spending four verified proposals over two rounds was effective. The same information with the current intercept removed performed worse on both models.

13. **Does P6 beat P2 by width?** Pooled over 576 and 1,152, P6 beat P2 on in-panel retention on both datasets. The clearest individual-width result was at 1,152. Wikipedia at 576 missed the practical criterion.

14. **Does P6 beat ordinary at equal cost?** Under the same 19-world, one-backward ceiling P6 had lower panel error than ordinary. Ordinary differentiated one row and ran faster, so exact total time is different. The three-row IG exchange comparator exactly matched forward and backward work and still had greater panel error.

15. **How does it compare with Owen and IG?** IG ranking alone had substantially higher mean panel error. The cost-panel permutation Owen-guided search was more expensive and slightly more faithful on the two tested links in aggregate. The original author solver did not complete at the registered cap.

16. **What costs dominate?** The common census, native context, verification and candidate evaluations all contribute. P6’s three derivative worlds are batched, and proposal construction takes CPU time. Isolated serving and pooled component timings are in COMPUTE_COST.md.

17. **Which components combine?** The reference-specific initializer and bounded double-exchange neighborhood improved the selection objective independently and in combination. Reallocating the magnitude start to an additional later proposal further improved it.

18. **What did pruning remove?** Final backward elimination removed no further components. One shorter round saved six worlds but breached the native quality tolerance. The magnitude fallback was removed earlier during refinement.

19. **Does reference transfer improve?** No independently supported unseen-reference advantage over P2. Wikipedia’s mean difference was small and uncertain. On Reddit P6 worsened unseen error by 0.0400 logit.

20. **What contribution is supported?** A native, one-backward, 18-world reference-local sparse selector improves in-panel historical feature sufficiency over strong search controls on fresh large pools. It exposes a measurable panel-versus-transfer tradeoff.

## Evidence and reproduction

[Research tree](RESEARCH_TREE.md) · [Frozen configuration](locks/freeze.json) · [SOTA comparisons](SOTA_COMPARISON.md) · [All measured figures](FIGURES.md) · [Example historical explanation](examples/reddit_loss.json) · [Reproduction and API](REPRODUCE.md)
