# Where a low-call temporal feature explainer stops scaling

Frozen P4 kept its approximately 19-world selection cost at 1,152 original historical coordinates. Its registered large-pool sufficiency advantage failed. P2 found lower-error sets on both Wikipedia TGN and Reddit TGAT, and the difference remained on independently audited functionally active pools. Fewer logical worlds translated into a substantial Wikipedia warm-time reduction but little Reddit end-to-end savings. The class-project contribution is a measured scaling limit and a reproducible benchmark for improving it.

## Independent results

| dataset | method | panel | worst | unseen | tail | suppression | absolute | worlds | back | warm_s | end_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | P | 0.27652 | 0.44021 | 0.63083 | 1.3844 | 0.27567 | 0.43518 | 22 | 1 | 0.089427 | 0.17435 |
| reddit | P2 | 0.23075 | 0.46921 | 0.64487 | 1.3943 | 0.23356 | 0.41554 | 26.078 | 2.3594 | 0.11071 | 0.19563 |
| reddit | P3 | 0.28985 | 0.54459 | 0.65862 | 1.417 | 0.34316 | 0.38903 | 40 | 1 | 0.11516 | 0.20008 |
| reddit | P4 | 0.31957 | 0.6646 | 0.67194 | 1.4393 | 0.11025 | 0.34719 | 19 | 1 | 0.1077 | 0.19262 |
| reddit | ig | 0.54111 | 1.0303 | 0.70631 | 1.4955 | -0.074337 | 0.26308 | 16 | 4 | 0.092255 | 0.17717 |
| reddit | matched | 0.28205 | 0.58417 | 0.66207 | 1.4319 | 0.14225 | 0.37196 | 18.953 | 1 | 0.082476 | 0.16739 |
| reddit | wrap_ig | 0.24769 | 0.50199 | 0.63765 | 1.389 | 0.23433 | 0.42827 | 37.953 | 5 | 0.15627 | 0.24119 |
| wiki | P | 0.048713 | 0.071766 | 0.24622 | 0.61632 | -0.003012 | 0.19361 | 22 | 1 | 0.55576 | 1.1272 |
| wiki | P2 | 0.03976 | 0.079945 | 0.2461 | 0.61821 | -0.0042566 | 0.19549 | 26.01 | 2.3542 | 0.7771 | 1.3485 |
| wiki | P3 | 0.10386 | 0.21546 | 0.2903 | 0.68291 | 0.073491 | 0.12662 | 39.865 | 1 | 0.80952 | 1.3809 |
| wiki | P4 | 0.049282 | 0.10161 | 0.2416 | 0.61409 | -0.0013006 | 0.18832 | 18.969 | 1 | 0.52849 | 1.0999 |
| wiki | ig | 0.13447 | 0.26902 | 0.25072 | 0.62051 | -0.0066613 | 0.15014 | 16 | 4 | 0.89294 | 1.4644 |
| wiki | matched | 0.040404 | 0.080405 | 0.24427 | 0.61144 | -0.0029932 | 0.19691 | 18.885 | 1 | 0.50018 | 1.0716 |
| wiki | wrap_ig | 0.041046 | 0.082434 | 0.24714 | 0.61917 | -0.0041216 | 0.19751 | 37.906 | 5 | 1.2708 | 1.8422 |

These are the prespecified 576- and 1,152-cell regimes, averaged over k=4,8,16,32, all seeds within each link, and 24 fresh links per dataset. “Panel” is mean absolute retained-logit error over the fitting mean and two empirical donors. “Tail” is the mean of the two worst errors among eight strictly value-disjoint donors. Positive suppression means removal reduced the factual predicted-class logit. Warm and preparation-inclusive seconds are reported separately.

## Registered hypotheses

| dataset | method | metric | n | matched_cases | p4 | other | diff | lo | hi | block_lo | block_hi | lower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | P2 | panel | 24 | 192 | 0.31957 | 0.23075 | 0.08882 | 0.059406 | 0.1231 | 0.06006 | 0.11837 | 0 |
| reddit | P2 | unseen | 24 | 192 | 0.67194 | 0.64487 | 0.027066 | 0.010985 | 0.046984 | 0.0080834 | 0.050166 | 0.16667 |
| reddit | P2 | end_s | 24 | 192 | 0.19262 | 0.19563 | -0.0030033 | -0.0092169 | 0.0030354 | -0.010275 | 0.0031761 | 0.625 |
| wiki | P2 | panel | 24 | 576 | 0.049282 | 0.03976 | 0.0095219 | 0.0047174 | 0.014771 | 0.0043164 | 0.016358 | 0.083333 |
| wiki | P2 | unseen | 24 | 576 | 0.2416 | 0.2461 | -0.0044993 | -0.010916 | 0.0030342 | -0.0093364 | 0.0016984 | 0.66667 |
| wiki | P2 | end_s | 24 | 576 | 1.0999 | 1.3485 | -0.2486 | -0.30538 | -0.19395 | -0.30737 | -0.19618 | 1 |

**H1, quality.** P4 had greater panel error than P2 on both models. **H2, efficiency.** Preparation-inclusive time fell from 1.349 to 1.100 s on Wikipedia and from 0.196 to 0.193 s on Reddit. Neither dataset met the registered speed and fidelity conditions. **H3, scaling.** The P4-minus-matched panel disadvantage grew between the small and large regimes by 0.00786 [0.00430, 0.01233] on Wikipedia and 0.03646 [0.02018, 0.05524] on Reddit. **H4, robustness.** Wikipedia’s unseen point estimate favored P4 but allowed material worsening. Reddit’s unseen error increased. **H5, meaningful signal.** The large-pool panel loss persisted on the materially active confirmation strata. These changes concern frozen-model interventions.

## What accounts for the gap?

At 1,152, P4 used exactly the same realized forward and backward counts as ordinary exchange in 279/288 Wikipedia and 94/96 Reddit cases. P4’s excess panel error on that subset was 0.01285 [0.00774, 0.01878] and 0.04777 [0.02284, 0.07592]. The ordinary initializer started from better native sets on average. The most informative next test is whether one existing proposal batch spent on retained-state calibration improves the initial exchanges. [Search traces](tables/surrogate.csv) · [Matched resource contrasts](tables/same_cost.csv)

## Scope

We enumerated structural reachability for 56 targets, tested 48 independent links, ran all six branches, and held both native predictors fixed. The primary nested pools use up to 12 events with bounded affected-state count. Twelve donors cannot represent every historical path. Expensive baseline comparisons cover two prespecified links per dataset and a single Wikipedia seed. At six and twelve donors the pinned Owen solver exhausted its cap. A separately labeled permutation estimator completed those comparisons. Full-size exact optima are unknown. Results are conditional on shared histories and these checkpoints. No additional frozen dataset with a qualified raw-feature replay was enrolled.

## Research questions

1. **How many raw coordinates are reachable?** The median independent Wikipedia link had 28,003.5 reachable events, or 4,816,602 raw coordinates. Reddit had 189.5 events, or 32,594 coordinates. The fractional event count is a median across 24 integer counts.

2. **How many have measurable influence?** We measured a sample. Weighted estimates across three development links ranged from about 2,903 to 9,740 material cells on Wikipedia and 1,376 to 13,008 on Reddit. The sampling uncertainty is substantial, especially in rare strong-signal strata. In the independent final width increment, 42.7% and 60.4% of sampled cells were material, respectively.

3. **How does width change the problem?** At fixed k the newly eligible complement must now be replaced, increasing the native intervention size. The 72→144 and 288→576 transitions hold event count fixed. The 144→288 and 576→1,152 transitions hold cells per event fixed. All four transitions increased P4 panel mean in both datasets.

4. **Does P4 preserve fidelity as more events enter?** No at these fixed budgets. From six to twelve donors at 96 coordinates each, its mean panel error rose from 0.0282 to 0.0704 on Wikipedia and 0.1568 to 0.4824 on Reddit. Other methods also faced a harder game.

5. **Does it beat P2 at any registered scale?** It missed the primary large-regime margin on both datasets. At width 72 Reddit P4 had a descriptive 0.00087 mean improvement, below the practical margin, with interval spanning zero.

6. **Does it beat Owen-guided selection?** At width 144 on the two-link cost panels, author-guided search had better panel fidelity on both datasets. P4 had lower unseen mean, particularly on Reddit. Above 144 the original author-solver test exceeded its cap. Large-width two-path Owen-guided search had lower panel error and much higher time on the two tested links per dataset. Broad large-width superiority over author Owen is unresolved.

7. **How does IG scale?** The nominal IG16 acquisition is 16 differentiated worlds in four backward calls at every width. A wider or deeper native computation can make each world more expensive. At 1,152 cells, panel error was 0.166 on Wikipedia and 0.739 on Reddit for pure IG ranking. Native search after IG improved these to 0.058 and 0.376 with higher cost.

8. **Is singleton ablation practical?** It supplies exact observed-background feature effects for the fitting mean at d worlds. At 1,152 every complete ranking exceeded the 128-world regime. Preparation-inclusive mean time on the cost panel was 14.60 s on Wikipedia and 2.30 s on Reddit.

9. **Does native greedy remain competitive?** It completed k=32 on both two-link panels at widths 72 and 144. At 1,152 it only supplied k=4 on the two Wikipedia links and one Reddit link within the 8,192-world cap. No full-roster greedy claim is supported at that width.

10. **How much efficiency comes from shared caching?** Independent six-world tests show a clear scalar-to-batch speedup at large width. Cold-process and repeated costs differ sharply. All methods had equal cache access. These experiments measure common infrastructure savings but cannot assign an exact percentage of the P4–P2 time difference to caching.

11. **Does the full historical gradient dominate cost?** At 1,152 the P4 backward took 0.104 of 0.382 mean selection seconds on Wikipedia and 0.011 of 0.093 s on Reddit. Native search replay took 0.229 and 0.035 s, respectively. Candidate scoring and other Python work cost the remaining selection time. One backward was not the dominant end-to-end cost.

12. **Does temporal depth change the method ordering?** The small depth-controlled pools gave mixed results. P2 had the lower mean panel error on deep recurrent Wikipedia donors. Reddit P4 was slightly better on second-hop development donors. Temporal age, intervention size and functional signal co-vary. The evidence does not isolate a causal depth effect.

13. **What happens with substantial functional signal?** In confirmation increments where at least half the four audit cells were material, P4 minus P2 panel error at large widths was +0.00982 on Wikipedia and +0.09913 on Reddit. The separately enriched development sample also produced mixed results across datasets.

14. **Does P4 generalize to unseen values?** Its large-regime unseen mean was lower than P2 by 0.00450 on Wikipedia, with uncertainty spanning the registered 0.002 deterioration bound. On Reddit P4 was worse by 0.02707 [0.01099, 0.04698].

15. **Which methods led at low compute?** On the two-link panels, factual gradient and midpoint were the most frequent eight-world winners on Wikipedia and Reddit, respectively. The low-depth ordinary gradient exchange led most often at 16 worlds on both. Backward-call and runtime costs still differ.

16. **Which methods led at higher compute?** P2 was the most frequent winner on the tested cost panels at ceilings of 32, 64 and 128 worlds. The full-cohort IG wrapper had the lowest large-regime Reddit unseen mean among the core methods. At still higher cost, some Owen and greedy results improved individual endpoints with limited coverage.

17. **Did P4 improve the frontier?** P4 supplied useful low-call operating points in individual cases. Its registered quality-preserving efficiency test failed on both datasets. Even matching actual worlds and backward calls, ordinary exchange retained the logit more accurately at 1,152 on both models.

18. **What is the largest qualified scale?** 1,152 original historical feature addresses across 12 events, evaluated at all four feature budgets for all 48 confirmation links and four frozen checkpoints. A complete reachability census can be far larger.

19. **Which claims survived independent confirmation?** The selection-world cap transferred. Better large-width panel fidelity or quality-preserving speed versus P2 did not. The large-pool loss persisted in functionally active rings and under four-link block uncertainty.

20. **What should the next algorithm address?** The fitting-bank initializer increasingly misses sets that preserve the three native panel logits. The two native exchange rounds recover some error, but ordinary initialization and P2 still recover better sets. Target measured proposal quality near retained states under the same replay budget.

## Artifacts

[Research tree](RESEARCH_TREE.md) · [Native validations](NUMERICAL_VALIDATION.md) · [Compute and memory](COMPUTE_COST.md) · [SOTA comparison](SOTA_COMPARISON.md) · [Strict references](REFERENCE_GENERALIZATION.md) · [Original feature example](examples/wiki_gain.json) · [Reproduction commands](REPRODUCE.md) · [All 20 figures](FIGURES.md)
