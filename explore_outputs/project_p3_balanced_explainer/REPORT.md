# P3 · Historical feature explanations under competing fidelity objectives

**P3 increased predicted-class suppression on independent Wikipedia TGN and Reddit TGAT queries. It missed the registered balanced-fidelity goal on both.** P2 preserved the original predictions more accurately and achieved lower mean error on withheld reference values. P3 is a demonstrable alternative when positive suppression matters enough to accept those costs.

## Independent evidence

Fourteen fresh chronological query links per dataset were reserved before development. Each was evaluated at 4, 8, 16 and 32 selected original coordinates, with all three frozen Wikipedia seeds and the Reddit checkpoint. The table reports logit units, floor attainment as a fraction, and native selection worlds. Panel and unseen retention errors favor smaller values.

| dataset | method | in_mean | out_mean | out_tail | suppression | attain | worlds |
|---|---|---|---|---|---|---|---|
| reddit | P2 | 0.013033 | 0.063796 | 0.15338 | 0.055845 | 0.23214 | 26.339 |
| reddit | P3 | 0.03666 | 0.079798 | 0.17879 | 0.083387 | 0.625 | 40 |
| reddit | matched_policy | 0.045436 | 0.087056 | 0.19126 | 0.089217 | 1 | 40 |
| reddit | project_p | 0.016732 | 0.065292 | 0.16411 | 0.055531 | 0.23214 | 22 |
| wiki | P2 | 0.0029757 | 0.046396 | 0.16314 | -0.0028909 | 0.28571 | 22.054 |
| wiki | P3 | 0.02783 | 0.055056 | 0.17789 | 0.023591 | 0.41667 | 39.893 |
| wiki | matched_policy | 0.033999 | 0.055679 | 0.17586 | 0.029424 | 0.69048 | 39.893 |
| wiki | project_p | 0.003638 | 0.047053 | 0.16602 | -0.0029158 | 0.28571 | 22 |

Relative to P2, P3 raised floor attainment by 13.1 percentage points on Wikipedia (paired 95% interval 6.0 to 20.2) and by 39.3 on Reddit (21.4 to 58.9). Mean panel error increased by 0.02485 on Wikipedia (0.00667 to 0.05127) and 0.02363 on Reddit (0.01091 to 0.03927). Unseen mean error increased by 0.00866 on Wikipedia (−0.00169 to 0.01965) and 0.01600 on Reddit (0.00895 to 0.02431). The hard-rule comparator received exactly the same forward and backward counts in all 224 cases. It attained the floor on 69.0% of Wikipedia and 100% of Reddit cases, with worse mean retention than P3. [Intervals and cohort](INDEPENDENT_CONFIRMATION.md) · [All baselines](SOTA_COMPARISON.md)

## What the native interventions reveal

For a fixed reference and subset the signed keep discrepancy plus the signed removal effect equals the total eligible-pool effect plus a measurable complement interaction. This places a lower bound on retention error if positive suppression is required. The bound was strictly positive on 45.4% of Wikipedia and 38.7% of Reddit panel observations for the frozen masks. The calculation establishes a constraint on these masks. It leaves open whether a different subset could have a sufficiently large interaction to escape it. [Derivation and measurements](THEORY.md)

## Algorithm and research decisions

One factual full-path backward pass supplies signed first-order credits on original historical addresses. Native panel keep and remove measurements anchor two rounds of exchange proposals. A separate verification pass evaluates the selected set on the panel and eight withheld references. One call costs at most 40 selection worlds and 22 verification worlds. [Frozen algorithm and callable](FINAL_PRUNED_ALGORITHM.md) · [Runtime and memory](COMPUTE_COST.md)

All six families ran. A soft removal-shortfall penalty won the tournament among newly developed policies. Two-feature exchanges raised suppression on their own but failed the combination test. A target-oriented initializer failed its refinement gate. Five simplifications were tested on separate pruning links. None passed the registered tolerance on both datasets. [Research tree](RESEARCH_TREE.md) · [Pruning](PRUNING_RESULTS.md) · [Measured figures](figures)

## Answers to the 24 research questions

1. **Why can P2 retain a prediction with weak removal?** The signed total effect of replacing the whole eligible pool was negative on 42.9% of Wikipedia and 40.5% of Reddit panel observations. Near-additive complement behavior then limits positive suppression at low retention error.

2. **How much does cancellation explain?** Adjusted complement-cancellation slopes for unseen error were −0.0473 and −0.0226. This contradicted the proposed positive association. On Reddit, more cancellation was associated with weaker removal.

3. **Does joint keep/remove search improve balance?** It improved suppression but worsened retention and failed the balanced endpoint.

4. **Does Pareto selection beat hard constraints?** The ideal-point choice lowered mean panel error in both tournament cohorts and attained the floor less often. Neither dominated the other.

5. **Which reference risk transferred best?** Among bank-transport variants, mean risk had the lowest unseen mean on Reddit and CVaR50 the lowest on Wikipedia.

6. **Did conditional donors help?** Against random empirical donors at comparable cost, unseen mean fell on Reddit and rose on Wikipedia.

7. **Did CVaR improve the tail?** Against maximum-risk scoring, CVaR50 lowered measured unseen CVaR75 on Wikipedia and raised it on Reddit.

8. **Did adaptive discrete search beat residual exchange?** Some proposals improved one development endpoint. The frozen P3 search had higher retention errors than P and P2 on both independent datasets.

9. **Were beams and double swaps worthwhile?** The beam reduced development unseen error relative to hard single-swap search. Double swaps improved hard-rule floor attainment. Combining double swaps with the soft rule failed.

10. **Did gradient refresh help?** At equal one-round depth, refresh added backward cost without improving attainment on either development cohort. Unconditional refresh remained a strong independent retention baseline.

11. **Did a residual surrogate help?** The ridge update made small, inconsistent changes relative to hard-constrained individual exchanges.

12. **Did masks yield useful discrete subsets?** Rounding increased mean retention error on Reddit, slightly decreased it on Wikipedia, and was sensitive to initialization. The hybrid lost the tournament.

13. **Were measured interactions worth modeling?** Adding 18 measured pair interactions to signed singleton selection gave the same aggregate suppression on both development cohorts. This result covers the sampled structural pairs.

14. **Did adaptive world allocation help?** At 28 worlds per query on average, priority allocation worsened unseen mean error on both datasets. Attainment rose on Wikipedia and fell on Reddit.

15. **What did the six branches contribute?** A supplied the selected operating point. F verified batching and cache reuse. B rejected the proposed regularizer. C, D and E quantified alternatives and their tradeoffs.

16. **Which components worked together?** Native keep/remove measurements and residual-anchored individual exchanges survived removal tests. The separately proposed soft-rule/double-swap combination failed its incremental gate.

17. **Which complexity proved unnecessary?** Bank transport, gradient refresh, cancellation penalties, fractional masks and double swaps were excluded before freezing.

18. **What did final pruning save?** None of five simplifications met both datasets’ quality tolerances. Full and released policies had identical logical cost and masks.

19. **Did P3 beat P and P2?** It improved average suppression and had worse retention than both on both independent cohorts.

20. **Did P3 beat strong ranking and search baselines?** It occupied a nondominated point among the evaluated methods. Owen had lower unseen mean and tail errors, the matched hard rule attained the floor more often, and P2 had the lowest panel error.

21. **Did improvement replicate across models?** The suppression gain and panel retention loss replicated across the two dataset/model pairs.

22. **Did P3 generalize to unseen replacement values?** Mean unseen error increased relative to P2 on both datasets. The Wikipedia paired interval includes zero. All 14 Reddit query averages favored P2.

23. **What tradeoffs remain?** P3 uses one backward but up to 40 selection worlds plus 22 verification worlds. Its measured fidelity is conditional on its three-event candidate pool, feature budget, orientation and reference distribution.

24. **What is the class-project contribution?** A working original-coordinate explainer and a native intervention identity that helps explain the measured retention/suppression conflict. The independent benchmark does not support replacing P2 for retention.

## Limits and next experiment

Three enrolled events leave much of the history outside the intervention game. A separate 96-coordinate check covered two prespecified links per dataset. Upper-tail estimates use eight value-disjoint donors. Architecture and dataset change together. The soft rule is a useful class-project demonstration of the quality tradeoff. General superiority and an intrinsic temporal mechanism remain unsupported.

The most discriminating next experiment is exact enumeration in small, structurally sampled raw-feature games on fresh queries. Comparing each achieved point with its exact attainable keep/remove frontier would separate unavoidable objective conflict from search regret. [Failure analysis](FAILURE_ANALYSIS.md) · [Reproduction](REPRODUCE.md)
