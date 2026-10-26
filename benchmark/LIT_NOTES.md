# Literature notes for the cancellation-explainer benchmark (2026-10-20)

Read in full: QIEA-TGX (AAAI-26) and QIEA-TGX+ (IEEE Access, attached PDFs); CoDy/GreeDy
([arXiv 2403.16846](https://www.alphaxiv.org/abs/2403.16846)); Feature-induced Information Flow
([2606.27201](https://www.alphaxiv.org/abs/2606.27201)); DeepLIFT ([1704.02685](https://www.alphaxiv.org/abs/1704.02685));
Writers and Cancellers ([2606.07560](https://www.alphaxiv.org/abs/2606.07560)). Targeted passages: TGNNSHAP
([2604.24078](https://www.alphaxiv.org/abs/2604.24078)), Hidden Heroes and Gradient Bloats
([2602.01442](https://www.alphaxiv.org/abs/2602.01442)), MemExplainer ([2607.07716](https://www.alphaxiv.org/abs/2607.07716)),
TempME ([2310.19324](https://www.alphaxiv.org/abs/2310.19324)). T-GNNExplainer (ICLR 2023) and PGExplainer
([2011.04573](https://doi.org/10.48550/arxiv.2011.04573)) were not returned by the alphaXiv connectors; their behaviour here is
taken from the native source code and the QIEA papers' descriptions.

## Why QIEA-TGX(+) wins where it does
- Search = 500 black-box evaluations of sets observed from a qubit vector (init beta^2 = 0.5). The
  structure-aware observation visits 1-hop events first in random order and only observes a 2-hop event
  if one of its 1-hop connectors is still present; observation stops at the budget. For CF this means the
  typical sample deletes ~half of the 1-hop events and never wastes budget on already-disconnected 2-hop
  events. This prior alone explains much of QIEA's CF strength (QIEA paper Table 2: the optimization adds
  up to 25% on Reddit CF).
- Q-gate rotation (0.01pi) is slow; with 500 evaluations QIEA is close to "best of 500 draws from a good
  prior, slowly sharpened". QIEA-TGX+ adds two step-size scales (ARGO), early stopping (150 stagnant
  iterations) and a bit-flip post-optimization on undetermined qubits; gains over QIEA-TGX are small
  (<= 0.015 in Table 2) except factual/non-existing TGN-Wiki.
- Factual cells have small fidelity because keeping <= 20% of events rarely beats the full graph; QIEA's
  advantage there is search over which small kept subset pushes the prediction furthest.

## Why GreeDy wins where it does
- Sequential best-single-event moves with exact evaluations (N evaluations per step, early stop when no
  move improves). It captures interactions conditional on the current set, at the cost of many forward
  passes (it is not capped at 500; on Reddit it used ~1.9k-2.5k in the earlier v1 run).
- It fails when each single move shows no gain but a group does: redundancy / OR structure. Hidden Heroes
  reports the same phenomenon in transformers: components "individually dispensable but collectively"
  essential, with joint ablation 14x larger than individual ablations predict.

## What cancellation information gives that a black-box search lacks
- DeepLIFT (RevealCancel) and Writers/Cancellers both show that a small net effect can hide large opposing
  contributions; removing one side releases the other ("removing the two groups separately produces
  substantial changes in opposite directions, while removing both has almost no net effect"). A black-box
  search only sees net effects of sampled sets, so masked events look irrelevant and are rarely tried
  together with their partners.
- Our packet decomposition of TGAT (exact first-layer state changes per deleted event, composed and pushed
  through the exact top attention/merger/decoder) predicts joint effects of thousands of sets per target at
  partial-computation cost, including (i) cancellation between an event's routes, (ii) cancellation and
  superadditivity between events through the top-layer softmax, (iii) redundancy collapse. The earlier
  project already measured 24-27% qualified cancellation among eligible event-query readouts.
- Closest prior route-level attributions (Feature-induced Information Flow, MemExplainer, GNN-LRP) are
  relevance propagations (LRP-style, conservation-based). MemExplainer notes that top-k selection by
  relevance is unfaithful because of the non-linear logit-to-probability map and therefore optimizes the
  selection. That argues for using the decomposition as a set-level predictor inside a search, not as a
  ranking.
- TGNNSHAP uses KernelSHAP over events with mean imputation of missing events (not deletion); TempME trains
  a motif explainer with an information bottleneck. Neither runs natively on the QIEA host as copied.

## Design implications
1. Use the cancellation surrogate to propose sets (including masked events and cancelling partners) that a
   black-box prior would rarely sample, and spend native evaluations only on verification/correction.
2. Keep QIEA's structural knowledge available to every search variant (1-hop priority, no deletion of
   disconnected 2-hop events), so a win cannot come from the prior alone.
3. Ablation must keep search and budget fixed and replace only the set-level predictor by additive net
   single-event effects (exact singletons), so any gain is attributable to modelling route cancellation.
4. TGN needs a context-aligned packet decomposition that reproduces the native head/mask coupling
   (head h of slot b uses the padding mask of slot (2b+h) mod B), or the surrogate ranks sets wrongly.

## Wave 6S reading (2026-10-25; literature scout, IDs located via alphaXiv/OpenAlex)

**Temporal-GNN explainers**
- TGIB (2406.13214) and ST-TGExplainer (2605.19822): self-explaining temporal GNNs trained with an information
  bottleneck. They are not post-hoc and have no search to borrow. ST-TGExplainer's split into stability and
  transition events is a cheap block type.
- Temporal Motif Signatures (2606.01176): motif counts as encoder features, not an explainer. Repeat, reciprocal and
  wedge groups are natural block units.
- T-GNNExplainer (ICLR 2023, secondhand): MCTS explorer plus a pretrained navigator.
- MemExplainer (2607.07716), FIF (2606.27201), TGNNSHAP (2604.24078), GRExplainer (2512.22772) and CoDy (2403.16846)
  are additive or rank-based. None predicts within-set interactions or verifies with native forwards.

**Subset-search GNN explainers**
- SubgraphX (2102.05152): MCTS with Monte-Carlo Shapley rewards; about 100 forwards per reward.
- GStarX (2201.12380): Hamiache-Navarro surplus, the closest analogue of our pair synergy; top-k selection.
- SeeExplainer (2607.21381): granular-ball block deletion.
- DR-CFGNN (2606.22033): relies on another explainer, so it is excluded for us.
- XPlore (2603.04209): relaxed-mask optimisation.
- Comparative CF study (2609.05113): exhaustive search over small edits.
- CF-GNNExplainer (2102.03322): thresholded mask loop.

**Interaction indices**
- Shapley-Taylor (1902.05622).
- Faith-Shap (2203.00870): our ridge residual is a Faith-style fit with a mechanistic offset.
- SHAP-IQ (2303.01179) and SVARM-IQ (2401.13371): black-box sampling that needs thousands of evaluations.
- AxFi (2508.11959): a factual keep-set must hit every minimal CF set.
- Aumann-SHAP (2603.14014).

**Discrete and subset optimisation**
- BOCS (1806.08838): an order-2 surrogate plus Thompson sampling; the packets act as a BOCS model with a mechanistic
  prior mean.
- COMBO (1902.00448): screen 20k random points, then local search.
- GP-Hedge for BOCS (2605.10856): dedup / tabu.
- GenTuRBO (2610.16992): structured proposals screened down to a batch of 8.
- CE-surrogate (2009.09043): CEM with surrogate-augmented elites; continuous.
- CEM canon: Rubinstein 1999, de Boer et al. 2005 (DOIs only).

**Closest prior work to the standalone design**
- 2605.22385: walk-relevance subgraph surrogate plus greedy selection. It is static, has no signed pair terms, no
  native verification and no residual.
- MemExplainer: additive, unverified.
- GUIDED-AP (2610.27393) and AtP-HVP (2606.09899): a linear estimate plus a native residual / second-order fix, but no
  subset search.
- For S2: CE-surrogate CEM (continuous, black-box GP, no mechanistic prior, no blocks).
- Not found: a CEM initialised from a mechanistic Banzhaf / cancellation index, or blocks seeded by predicted
  cancellation, for (T)GNN explanation.
- Still to check in the novelty review: DEGREE, Writers/Cancellers (2606.07560), ejection chains (operations
  research).

## Wave 6S round 2 reading (2026-10-25; literature scout via alphaXiv/OpenAlex; TemGX secondhand)

**Search under a small budget**
- MCBO benchmark (2306.09803): 48 combinatorial-BO variants at 200 evaluations.
  - Exhaustive local search is best at very low budgets; GA does better with more steps.
  - Dynamic Hamming trust regions beat global approaches.
- CASMOPOLITAN (2102.07188): a Hamming trust region that grows on success and shrinks on failure.
  - At the minimum radius it restarts at the UCB maximiser of a GP fitted on earlier local optima, not at a random point.
  - Batches of up to 8 cost nothing significant under a fixed budget.
- Bounce (2307.00618): nested bins with a per-bin budget proportional to the bin's dimension; a bin splits after a
  stall. BODi's gains depend on an artificial optimum structure.
- BruSLeAttack (2404.05311): l0-capped swaps whose size decays over time, with a Dirichlet influence posterior
  initialised from a prior map. 84.3% vs 65.8% attack success against stochastic swaps, at 4k queries.
- FMQA (2507.18003): exploits a quadratic surrogate one evaluation at a time (S1's family).
- ILP-BO (2609.33131): solves the surrogate exactly, with a Hamming margin around points already observed.
- Hybrid-model BO (2603.11199): a mechanistic mean plus a GP on the missing terms converges much faster.
- divTuRBO1 (2511.00750): enforces a minimum distance to earlier elites.

**Novelty checks**
- DEGREE (2305.12895): a mechanistic target/background split of the forward pass for any node group, then greedy
  agglomeration.
  - Overlap: a non-additive mechanistic set score.
  - Differences: no signed per-route/head pair terms, no cap or CF objective, no native verification, no residual,
    and the GNN is static.
- Writers and Cancellers (2606.07560): signed per-head, per-source terms validated by interventions. It has no set
  predictor and no search.
- GNN-LRP (2006.03589) and Relevant Walk Search (2605.23673): signed walk relevances, but the search maximises
  absolute relevance, so cancellation is treated as an obstacle.
- FlowX (2206.12987) and FSX (2601.14730): flow-based scores turned into rankings or blocks; unsigned and static.
- Ejection chains (Glover; Sontrop et al., doi 10.26481/umamet.2005013): a standard compound move from operations
  research. Using the packets as its reference structure would be ours.

**Newer explainers**
- Trace-guided intervention search (2609.11170): mechanistic candidate edits and top-K compositions under a cap,
  checked by exact replay. It uses fewer evaluations than black-box greedy (75-80% fewer). Its predictors are
  neuro-symbolic (LiFTER, TLogic) and its gap is unsigned.
- TemGX (ICLR-26, secondhand): structural influence plus time decay, then verification.
- CTM-Explainer (doi 10.1007/s41019-025-00321-x): RL over counterfactual temporal motifs.
- RACE (2609.37650): search over relation-type subsets.
- ATEX-CF (2602.06240) and G2I (2608.23835): static CF explainers.

**Closest prior work to the standalone design (so far)**
- 2609.11170: mechanistic proposals plus capped compositions plus exact replay; no signed routes and no residual.
- DEGREE.
- FSX.
- BOCS and hybrid-model BO: the optimisation analogues.

No prior work found turns a signed per-route cancellation decomposition of a TGNN into a set predictor that drives a
capped, natively verified search with a residual.
