# Project P · Which historical features preserve a temporal prediction?

**A six-proposal search improved sparse historical feature selection on two frozen temporal graph predictors. The gain over matched-cost search cleared the registered practical margin on Reddit and fell short on Wikipedia.** The improvement came from measuring the current subset’s actual logit before proposing an exchange. The evidence supports a useful selection technique for a declared panel of replacements. It does not establish superior marginal feature attribution or robustness to other replacement values.

## A. Existing SOTA

TGNNSHAP genuinely supports historical event-feature attribution through hierarchical Owen credits. We ran its feature routine on a supported Wikipedia TGAT and obtained 174 entries for one expanded event, including structure and time. Its author solver was then adapted to a fixed-topology, fixed-time native historical logit game. MemExplainer’s author attribution stage reproduced 36 event-level scores exactly on its supported frozen architecture. Feature-induced Information Flow/NRM describes modular information flow and pools event-level contributions; a compatible public raw-coordinate implementation could not be verified. Neither event method was assigned an invented feature score. The author-host examples used locally archived weights and bounded cases. The published aggregate benchmarks were not reproduced. [Literature and versions](LITERATURE_AUDIT.md) · [Executed author examples](SOTA_REPRODUCTION.md)

## B. Validated weakness

**Credits, even exact ones, do not choose the best sufficient subset.** On 4 development links × 3 frozen seeds, exhaustive eight-cell games gave mean fitting-reference k=4 retention errors of 0.000227 logits for exact Owen ranking, 0.000115 for greedy retention and 0.000083 for the optimum. This small difference does not impugn the Owen definition. At 64 cells, optimizing and discretizing a sigmoid mask scored 0.00916 worst-reference error versus 0.00202 for simple gradient-magnitude ranking. A six-mask greedy portfolio was a stronger direct competitor. One-round optimization against a fixed gradient surrogate lost to that portfolio in development.

All six discovery families were investigated before selecting the problem. Exact cross-event interactions averaged about 7×10⁻⁸ logits in the eight-cell sample. Direct attention and recurrent paths both contributed, and full replay already covered them. Changes of reference affected selected identities, while resampling had little top-eight impact in the small diagnostic. Cached singleton runtime rose with candidate width. Prior synthetic results favored cheap ablation for planted-pair recovery. This evidence supported a fixed-cost, discrete, multi-reference **sufficiency** problem. [Failure candidates](FAILURE_CANDIDATES.md) · [Research decisions](RESEARCH_TREE.md)

## C. New algorithm

For each reference b, keep a set S of k factual event-feature values and replace its eligible complement to obtain logit f_b(S). Minimize the largest absolute difference from the factual logit. Compute full historical derivatives once. Start with two hard masks. For each reference, measure the retained logit of the incumbent and predict the effect of dropping one selected address and adding another using their signed factual derivatives. Verify the two best untested exchanges. Repeat once, returning the best measured set.

The API outputs event IDs, original raw columns, signed singleton first-order estimates, a verified joint removal and retention result, the candidate list, model-call counts and all search probes. The historical replay recomputes affected GRU and temporal-readout uses. For example, on Wikipedia query 134655, seed 11, k=8, the returned group included event 123398, column 15 (signed estimate −0.000807). Fitting-mean joint removal was +0.001865 logits and worst-panel retention error was 0.000304. [Algorithm and complexity](THEORY.md) · [Callable implementation](source/explainer_p.py) · [Complete example](traces/api_wikipedia_134655.json)

## D. Direct comparison on fresh links

Lower is better. Entries are mean worst-reference retained-logit errors, averaged over k=4, 8, 16, 32 and then across seeds and queries. The same two historical donors and 64 historical coordinates were eligible for every method on a query.

| Method | Wikipedia TGN · 12 links, 3 seeds | Reddit TGAT · 8 links, 1 checkpoint |
|---|---:|---:|
| Measured-residual exchange, frozen | **0.000936** | 0.009796 |
| Static six-mask exchange | 0.001651 | 0.018676 |
| Six-mask greedy portfolio | 0.001683 | 0.018069 |
| Same exchanges without residual correction | 0.001718 | 0.021206 |
| Exchange with fresh retained-mask gradients | 0.000953 | **0.008884** |
| Temporal Owen credit + objective-matched search | 0.001152 | 0.009149 |
| Temporal Owen credit, magnitude ranking | 0.003350 | 0.064807 |
| Full gradient × difference, magnitude ranking | 0.003021 | 0.064187 |
| Exact singleton ablation, magnitude ranking | 0.002993 | 0.064163 |
| Exact native backward greedy | 0.001484 | 0.012376 |

The frozen method used **22 model worlds including one backward** for selection, as did static exchange and the greedy portfolio. Seven additional worlds independently verified removal and retention. Relative to greedy, the mean gain was 0.000747 on Wikipedia (95% paired query-bootstrap interval 0.000103–0.001589) and 0.008273 on Reddit (0.003988–0.013940). Relative to static exchange, the gains were 0.000714 and 0.008881. Wikipedia’s 0.001 registered practical threshold was missed against both equal-cost controls. Reddit’s lower mean errors for Owen-guided search and gradient refresh came at approximately 1,036 and 28 selection worlds respectively. High-cost treatments are included in full. [All 24 comparator/variant results](SOTA_COMPARISON.md) · [Paired statistics](tables/paired.csv)

## E. Method ablations

Removing only the measured-residual correction increased error by 0.000782 (95% interval 0.000098–0.001819) on Wikipedia and 0.011410 (0.006249–0.017348) on Reddit. All 12 and all 8 aggregated targets favored the correction. Each query was a paired unit with all seeds, budgets and references retained. The controlled experiment supports the feedback mechanism within the panel. Additional derivatives provided little average benefit on Wikipedia and modestly better mean performance on Reddit. We kept the version frozen during development. [Ablations and budget curves](METHOD_ABLATIONS.md)

## F. Generalization

Wikipedia mean errors were 0.001406, 0.000688 and 0.000715 for seeds 11, 29 and 47. Three later chronological windows yielded 0.001465, 0.000995 and 0.000348. The route mix includes direct, mixed and recurrent-only donors with minimum depths 1, 3 and 8. These descriptive values do not isolate depth or time as causes. Reddit transferred the frozen algorithm to a separate graph and attention-only architecture. All targets, seeds and budgets passed numerical checks. Independent mutable Wikipedia replays on both final k=8 interventions for every target and checkpoint matched to within 3.2×10⁻¹³ logits. [Independent confirmation](INDEPENDENT_CONFIRMATION.md) · [Numerical audit](NUMERICAL_VALIDATION.md)

## G. Limitations and cost

The solver optimizes three declared replacement vectors. A fourth, unused Reddit reference raised error to **0.045666**, compared with **0.036164 for plain gradient ranking**. On Wikipedia the fourth fitting donor duplicated an in-panel reference at all eligible cells. There is no independent fourth-reference result on that graph. Small retention error can arise from cancellation or weak candidate influence. Optimizing retention also left room for stronger removal effects from S4 search. No causal or semantic importance claim follows.

Mean warm selection plus final verification took about **63 ms on Wikipedia** and **40 ms on Reddit**. Live cold examples took 1.99 and 3.98 seconds including context preparation. Comparable warm costs for the greedy portfolio were close. Previously built Wikipedia prefix banks occupy 121.4 MB per seed; their total construction cost was 12.49 seconds. All methods share this preparation. Only two donors and 64 eligible fields entered the confirmation search. Donors were chosen structurally with a preference for tractable affected cones. Effective target counts remain small and histories overlap even across adjacent time blocks. [Cost conventions](COMPUTE_COST.md) · [Failure analysis](FAILURE_ANALYSIS.md)

## H. Publication assessment

The result supports a **benchmark and a bounded historical subset-selection tool**. The controlled contribution is economical use of exact feedback under a declared panel. The solver itself uses generic gradient and local-search principles. A new TGNN-specific attribution mechanism, broad SOTA superiority and reference-independent robustness remain unsupported. The most informative next test is a preregistered, value-disjoint donor panel on fresh links from both graphs, with the same strong controls and an absolute practical margin. [Publication assessment](PUBLICATION_ASSESSMENT.md) · [Next experiment](NEXT_EXPERIMENT.md)

## Answers to the final research questions

| Questions | Finding |
|---|---|
| 1–4 · Original methods and reproductions | TGNNSHAP gives original raw-feature credits. IG, singleton ablation and KernelSHAP also operate on raw historical coordinates once supplied a qualified native evaluator. MemExplainer gives events and NRM describes flow. Original-host examples and the author-solver historical adapter have different status. |
| 5 · Sparse fidelity | Magnitude rankings preserve substantial signal, but objective-matched selection improved in-panel retention, including relative to simple subset search. |
| 6 · Joint effects | Owen marginal credit and observed joint removal differ by definition. Between-event nonadditivity in the exact local games was small. The strongest new evidence concerns subset selection rather than higher-order interaction discovery. |
| 7 · Memory paths | Both direct and recurrent routes mattered. Independent full replay supports coverage on measured cases. No intrinsic author-method omission was established. |
| 8 · Stability | Changing reference substantially changed ranked features. Resampling had little top-eight effect in the bounded development stress. Unseen Reddit reference performance weakened. |
| 9–10 · Bottleneck and residual problem | Repeated coalition/world evaluations dominate expensive solvers even after caching. A full gradient is cheap. Selection under several reference constraints remains harder than magnitude ranking or a static signed surrogate. |
| 11–12 · Target and mechanism | Minimize the worst retained-logit error at fixed k. Use the measured vector of reference residuals to screen one-for-one exchanges. |
| 13–15 · Difference, necessary component and output | Compared with static search, the incumbent intercept is corrected using actual native measurements. The matched ablation supports it on both graphs. The output contains original addresses and signed local estimates plus separately verified groups. |
| 16–18 · Primary and secondary outcomes | The method beats static and greedy search at equal world count. More expensive methods scored lower on Reddit. Removal and fourth-reference retention do not uniformly improve. |
| 19 · Total cost | 29 logical worlds including independent verification, one backward, shared prefix/model preparation and measured cold/warm latencies. |
| 20–22 · Transfer and significance | The in-panel improvement over equal-cost controls repeated across the two model/dataset settings. Paired target intervals exclude zero for the residual ablation. The primary Wikipedia improvement missed the prespecified absolute margin. One Reddit checkpoint limits architecture-level claims. |
| 23–24 · Contribution and unsuccessful hypotheses | Native raw-feature selection and controlled residual correction are supported. Intrinsic failure of Owen credit, prevalent cross-event interactions, an advantage from static surrogate optimization, and robustness to arbitrary donors are unsupported. |
| 25–27 · Open issue, readiness and next test | Usefulness for distinct, previously unseen reference vectors is unresolved. The scope supports a research artifact; broader method submission needs the proposed value-disjoint confirmation. |

The raw native intervention archive, target manifests, per-budget/seed/target tables, 15 figures and executable API are in this directory. [Reproduction instructions](REPRODUCE.md) · [Research-state ledger](RESEARCH_STATE.json) · [Measured figures](figures)
