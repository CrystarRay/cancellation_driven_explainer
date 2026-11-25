# Project P2 · Historical feature selection under a replay budget

**P2 improved transfer to value-disjoint Reddit references. It did not establish better balanced fidelity on Wikipedia or Reddit.** The class-project deliverable is a callable explainer that returns exactly k original historical event-feature addresses, their factual values and signed local contributions, and native keep/remove outcomes for the whole selected group.

The final algorithm selects by mean retention error over three reference worlds, measures the incumbent residual, refreshes its gradient when the linear prediction drifts, and stops early on a small residual. All six branches were tested. A separate combination cohort supported including stopping and conditional refresh. A separate pruning cohort rejected every further removal under the registered rules. **Post-combination pruning saved zero calls.** [Algorithm](ALGORITHM.md) · [Decision history](RESEARCH_TREE.md)

## Independent results

The benchmark used **18 new Wikipedia links × three frozen Final1985 checkpoints and 14 new Reddit links on the frozen TGAT**. Each query had 72 eligible raw coordinates from three historical events. Budgets were 4, 8, 16 and 32 coordinates. All methods faced the same eight withheld reference vectors per query, value-disjoint from the fitting bank. These are new tasks; Project P’s published two-event numbers are reproduced separately.

| Predictor and method | Worst in-panel retention ↓ | Mean unseen retention ↓ | Unseen worst ↓ | Suppression floor met ↑ | Selection worlds |
|---|---:|---:|---:|---:|---:|
| Wikipedia · Project P | 0.00751 | 0.07105 | 0.39329 | 56.0% | 22.0 |
| Wikipedia · **P2** | **0.00735** | 0.07129 | **0.39156** | 56.5% | 23.7 |
| Wikipedia · unconditional refresh | 0.00633 | 0.06947 | 0.38064 | 56.9% | 28.0 |
| Reddit · Project P | 0.02542 | 0.05692 | 0.16685 | 55.4% | 22.0 |
| Reddit · **P2** | **0.02307** | **0.05291** | **0.15039** | 55.4% | 26.8 |
| Reddit · unconditional refresh | 0.02178 | 0.05640 | 0.16493 | 55.4% | 28.0 |

The Reddit unseen-error reduction versus Project P was **0.00401 logits**, with a 95% paired target-bootstrap interval of **0.00048 to 0.00794**. The observed gain exceeded the registered 0.003 practical margin, floor attainment was unchanged, and in-panel error improved in the mean. The interval supports a positive effect; its lower endpoint is below the practical margin. A supplementary worst-panel solver given **exactly the same number of forward worlds and backward calls for each query and k** still lost 0.00341 on unseen Reddit donors (interval 0.00029–0.00685). This strengthens the scoped reference-transfer finding.

On Wikipedia, unseen mean error increased by 0.00024 versus Project P; the interval for the gain was −0.00293 to +0.00206. The exact-call comparator also achieved better in-panel fidelity than P2 by 0.00069. Neither graph met the registered balanced primary requirement. In particular, Reddit’s in-panel reduction of 0.00234 fell below the 0.003 margin and its paired interval crossed zero. Mean minimum predicted-class suppression remained negative on both graphs. Users requiring an acceptable suppression floor can inspect the returned per-query flag. [Independent confirmation](INDEPENDENT_CONFIRMATION.md) · [SOTA and matched-call controls](SOTA_COMPARISON.md)

## What the branches established

| Branch | Development conclusion |
|---|---|
| A · Balanced selection | Constraining native removal increased floor attainment, often at substantial cost in retention. Suppression-only search made this conflict clearer. |
| B · Reference robustness | Average-reference exchange won the registered tournament. Additional hard, diverse or conditional donors gave no universal improvement. A 25-reference proxy improved Reddit transfer but sacrificed too much common-panel fidelity. |
| C · Adaptive search | Conditional gradient refresh improved common-panel fidelity in development and earned its place in combination. Its advantage over fixed or always-refreshed search depended on the dataset and endpoint. |
| D · Continuous masks | Hard top-k masks were weak under the three-step compute budget. A discrete repair helped but did not beat the stronger gradient initializer. |
| E · Interactions | None of 180 development pairs crossed the registered materiality threshold. Double exchanges offered no consistent advantage over single swaps at the same world count. |
| F · Efficiency | Native batching sped up identical replay workloads by 2.80× on Wikipedia and 3.36× on Reddit. Early stopping saved calls for a subset of targets. The shared-prefix bank also benefits all baselines. |

At the terminal operating point, P2 required at most 28 selection worlds and 22 independent verification worlds. Warm selection plus amortized verification averaged **0.223 s on Wikipedia** and **0.070 s on Reddit**. Six sequential warm explanations took 1.15 s and 0.45 s respectively; rebuilding the full historical prefix for every method would overstate savings. P2 is nondominated on the measured four-dimensional quality–time frontier. Several other methods are also nondominated. [Compute accounting](COMPUTE_COST.md) · [Pareto frontiers](FIDELITY_COST_FRONTIER.md)

## Answers to the final questions

1. **Improving branches.** Reference averaging, conditional refresh and early stopping advanced through the development gates. Native batching delivered the clearest speed improvement for identical computations.
2. **Unsuccessful branches.** Suppression-constrained search missed retention tolerances. Projected masks and joint-swap proposals did not beat the strongest sparse selectors at their compute budgets. Donor mining sometimes optimized the wrong replacement patterns.
3. **Balanced fidelity.** The data show a tradeoff. Explicitly scoring removal can improve the floor while yielding a worse retained prediction.
4. **Unseen references.** P2’s Reddit gain over Project P replicated after matching calls. Wikipedia gave inconclusive to unfavorable transfer. Plain gradients or IG can have smaller unseen error at the cost of much worse in-panel error.
5. **Adaptive versus fixed.** Adaptive search did not dominate fixed search. The same-call worst-loss control was better on Wikipedia’s in-panel objective; P2 transferred better on Reddit.
6. **Differentiable masks.** Three continuous steps plus hard cardinality did not improve upon the retained architecture. The hardening gap alone does not explain every failure.
7. **Interactions.** The bounded census did not justify learning pair corrections. It cannot exclude stronger interactions elsewhere.
8. **Replay efficiency.** Shared prefixes and batched interventions preserved native outcomes and reduced measured latency. Both are applicable to competing methods.
9. **Complementary components.** Mean-panel selection, a small-residual stop and conditional derivative refresh passed the separate combination test together.
10. **Redundancy.** Donor mining, explicit suppression probes, continuous mask optimization and double exchanges did not earn inclusion. None of the components retained by combination qualified as redundant during pruning.
11. **Pruning removals.** Six backward-elimination attempts were rejected. No component was removed from the full combination.
12. **Pruning savings.** Zero beyond the branch-tournament exclusions. Equivalent configurations and identical verification masks were deduplicated in the harness.
13. **Full versus pruned.** Identical algorithm and masks; all reported differences between them are exactly zero.
14. **Stronger baselines.** Unconditional refresh produced lower Wikipedia in-panel and unseen error. Owen-guided search produced lower in-panel error on both graphs. On Reddit, IG produced lower unseen mean error than P2 but had roughly four times its worst in-panel error.
15. **Registered primary task.** A practically meaningful improvement in balanced fidelity was not confirmed on either graph.
16. **Quality–cost frontier.** P2 is a competitive nondominated operating point for the recorded metrics and environment. This does not establish uniformly better fidelity or runtime.
17. **Both datasets.** The external-reference improvement is supported on Reddit only.
18. **Limits.** Three donors per query, a finite reference distribution, overlapping histories, small development gates and a single Reddit checkpoint. An accurate retained logit can reflect cancellation. The signed coordinates estimate local finite effects and are not an exact credit allocation.
19. **Class project.** Yes. The artifact demonstrates complete temporal replay, an executable selector, a controlled ablation, disjoint-reference testing and a reproducible failure on the second operating domain.
20. **Most defensible contribution.** The strongest result is that changing how exact feedback is used can improve transfer to unseen empirical feature replacements at matched computation on one frozen temporal model. The equally important diagnostic is that excellent fitted-panel retention can coexist with poor donor transfer on another.

[Callable explainer](source/explainer_p2.py) · [Example with actual event IDs](examples/wiki_140355_11.json) · [Reproduction](REPRODUCE.md) · [Sixteen measured figures](figures)
