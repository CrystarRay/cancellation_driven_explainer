# Pre-registered hypotheses (written before the corresponding run)

## H1 - CGS v2 (round 1, dev only)
- Mechanism: a second-order packet surrogate (TGAT; first-order for TGN with exact native head/mask
  routing) predicts joint deletion/keep effects including route cancellation, inter-event
  cancellation and softmax redundancy. Using it to (A) propose beam-searched sets with synergy and
  redundancy-group blocks, (B) prune a native greedy to the top-6 predicted moves per step and (C)
  rank local moves around native incumbents lets 500 exact evaluations reach better sets than a
  black-box sampler (QIEA-TGX/+), an exhaustive-step greedy capped at the protocol budget, or the same
  search driven by additive single-event effects.
- Predicted effect: on dev cases, mean fidelity of `cgs_packets` >= every protocol-compliant baseline
  (QIEA-TGX native, QIEA-TGX Plus-base, QIEA-TGX+, GreeDy floor, GA-TGX, Random, PGExplainer floor,
  T-GNNExplainer, CoDy) in counterfactual cells, with W/T/L losses <= 20% of cases; `cgs_packets` -
  `cgs_additive` > 0 in every setting for counterfactual/existing.
- Cells: all 16 at phi=0.2 (+ CF/existing phi=0.1). Largest expected gains: TGN (previous slot-response
  surrogate ranked sets wrongly; new mask-routed packets rank random sets with rho >= 0.95), CF/existing.
  Smallest/most uncertain: factual (keep-mode surrogate MAE 0.5 logit on TGAT).
- Measurement: fresh-process replay fidelity; paired query bootstrap vs best baseline per cell on dev.
- Refuted if: `cgs_packets` <= `cgs_additive` on average across CF cells, or `cgs_packets` trails the best
  protocol-compliant baseline by > 0.01 in >= 2 of the 4 CF/existing settings.

## H2a - packet-screened QIEA-TGX+ dynamics (phase P)  [round 2, dev only]
- Mechanism: QIEA-TGX+ is the strongest dev baseline in most cells; its two-scale ARGO rotation, exchange,
  early stopping and post-optimisation explore better than QIEA-TGX's fixed small rotation. Screening each of
  its observations with the packet surrogate (best of 256 hop-aware draws, Banzhaf-initialised qubits) should
  inherit QIEA-TGX+'s exploration and add cancellation-aware selection.
- Prediction: `cgs_p` >= `cgs_sc` on average over CF cells and > QIEA-TGX+ in >= 12 of 16 dev cells; `cgs_p` >
  `cgs_p_additive` in every TGN cell.
- Refuted if `cgs_p` < `cgs_sc` by > 0.005 on average across the 16 cells, or `cgs_p` <= its additive ablation
  on average.

## H2b - bidirectional keep-mode packets (factual cells)  [round 2, dev only]
- Mechanism: TGAT keep-mode first/second-order expansion from the empty context is poor when a root context
  keeps many of its own events (MAE ~0.5 logit). Expanding such contexts around "all own events kept" instead
  should improve factual surrogate ranking and therefore factual fidelity.
- Prediction: TGAT factual cells improve over the parent by >= 0.002 mean with no CF change (option inert there).
- Refuted if TGAT factual dev fidelity does not improve over the parent.

## Round-2 diagnosis (dev only; failure analyst + wildcard scouts, budget ceiling check)
- All 42 TGAT-factual losses vs the best baseline are scorer ranking errors: in keep mode the packet expansion
  around "none kept" is exact up to 2 kept own events per lower context and underestimates denser contexts by
  -0.7..-2.6 logit (3-4 kept) and -2..-6.6 logit (>=5 kept); the argmax screen then never picks the denser, natively
  better QIEA sets. A 6x budget (3000 forwards) on 4 TGAT-Reddit fac/existing cases still trails QIEA-TGX+ on one.
- 33-63% of factual final explanations contain no-op events (2-hop events whose connecting 1-hop slot is absent);
  they occupy cap and cost duplicate forwards.

## H2c - density-aware residual correction (keep mode)  [round 2, dev only]
- Mechanism: the online ridge residual uses only event indicators, which cannot express the renormalisation error
  that grows with the number of kept own events per lower context. Adding per-context excess features
  e_c = max(n_c - 2, 0) and e_c^2 (n_c = kept own events of context c) lets the 500 native outcomes correct that
  bias, so the packet ranking of dense keep sets becomes usable. Cancellation stays in the packet mean predictor.
- Prediction: mean factual fidelity over the 8 factual cells > CGS-SC; TGAT factual cells improve by >= 0.001 mean.
  Ours > its ablation (same features on the additive scorer) in every factual cell.
- Refuted if the mean over the 4 TGAT factual cells does not exceed CGS-SC.

## H2d - hop-canonical sets (no-op stripping)  [round 2, dev only]
- Mechanism: a 2-hop event whose every connecting 1-hop event is absent from the evaluated graph is an exact no-op
  (recent-K then filter/compact, no backfill). Canonicalising every proposed set (clear no-op flips) before the cache,
  the cap check and the ridge design removes duplicate native forwards and frees cap for effective events.
- Prediction: >= CGS-SC on average over all 16 cells; factual cells improve; CF cells unchanged or better.
  Matched ablation uses the identical canonicalisation.
- Refuted if the 16-cell mean is below CGS-SC, or f(S) != f(canon(S)) on any of 20 random sets per setting
  (off-budget check before launch).

## Pre-registered for the final evaluation (from the round-2 audit)
- Native baselines use more full forwards than our 500 (QIEA-TGX/Plus-base 503; QIEA-TGX+ median 528-662, max 719;
  GA 542; GreeDy and T-GNNExplainer thousands). Primary comparison keeps them as natively run (conservative for us);
  a 500-forward-truncated variant is reported alongside.
- Wall-clock per case is reported as search time excluding post-hoc diagnostics (`search_seconds`).
- In factual cells the additive ablation gives every 2-hop event zero singleton gain (its slot is absent when kept
  alone). A context-conditioned additive ablation (2-hop gain measured with its connector kept) is run as a
  secondary ablation in factual cells and reported.

## Wave 3 (dev only; written before any wave-3 run)
Base = stack of the wave-2 options that improved on CGS-SC without CF regression: bidir (TGAT keep packets),
density residual (keep mode), canon (hop-canonical sets; pending its run), phase P only if it beats CGS-SC.
Remaining failing dev cells (wave 2): TGAT-Reddit fac/existed (-0.0002 vs QIEA-TGX+), TGN-Reddit fac/non-existed
(-0.0001 vs QIEA native). Diagnosis (wave-3 failure analyst): cell 1 losses are basin choice (QIEA+ sets are >= 6
moves from ours; per-case max of bidir/density beats QIEA+), plus one missed single swap (case 011); cell 2 losses are
two cases where smaller sets (few 1-hop events + their 2-hop events) win and were never proposed.

### H3a - size-diverse screened draws (s_size_mix=0.25, s_size_mix_1hop=0.5)
- Mechanism: 25% of the 256 draws screened per native evaluation get a size limit ~U{1..cap}; half of those also a
  1-hop limit, so small, context-dense sets reach the packet screen (where packets are exact for <=2 flips/context).
- Prediction: TGN-Reddit fac/non-existed improves (>= +0.0005) and becomes a dev win; no factual cell drops by more
  than 0.0005. Refuted if TGN-Reddit fac/non-existed does not improve over the base.
### H3b - diverse phase-C incumbents (c_diverse=0.6)
- Mechanism: local search around the top-3 natively evaluated sets that are pairwise Jaccard < 0.6 explores several
  basins instead of refining one. Prediction: TGAT-Reddit fac/existed improves over the base by >= +0.0002.
  Refuted if the mean over the 8 factual cells does not exceed the base.
### H3c - exhaustive 1-move sweep when it fits the budget (c_sweep=1)
- Mechanism: when the best set's unevaluated 1-move neighbourhood fits the remaining forwards, evaluate it entirely
  (packet-ordered), so small-N cases cannot miss a single improving swap (case 011). Prediction: small-N factual
  cases improve; TGAT-Reddit fac/existed >= base. Refuted if the 8-cell factual mean is below the base.
All three: matched additive ablation with identical search; run on the 8 factual cells (each option also changes CF
search, so the winner is re-run on all 16 cells + phi=0.1 in the wave-4/lock node before any decision).

## Wave 5 (after held-out v1 was spent; dev only; written before any wave-5 run). Priority: counterfactual first.
Held-out v1 (run 2db4ce3f, verifier PASS): 12/16 phi=0.2 cells + 4/4 CF/existing phi=0.1. CF misses: TGN-Reddit
CF/existing (vs wall-clock-matched QIEA-TGX+ only). Dev diagnosis (failure analyst, dev only):
- On TGN-Reddit the packet machinery costs 8-11 s/target, while the same search with the additive scorer costs 6-7 s.
- The matched QIEA-TGX+ gets 1.9-2.6 runs.
- Failing dev cells hinge on single cases where our phase S plateaus in one basin; QIEA-TGX+'s restart finds another.
- A fresh, disclosed held-out set v2 (plans_h2) is drawn and locked before any wave-5 run.

### W5-speed - same search, less overhead (engineering; no hypothesis about cancellation)
- Batched Banzhaf prior, cached phase-C pool features and incumbent moves, larger surrogate cache, cached root
  embeddings. Prediction: dev fidelity unchanged (|d| <= 0.001 per cell; equal answers except fp-rounding ties);
  TGN-Reddit search time -15% or more. Refuted if time drops < 10% or any cell's fidelity moves by > 0.002.

### W5a - masked-event re-seeding on plateau (counterfactual)
- Mechanism: when phase S has made no native gain for 100 evaluations, re-seed the qubits from a prior that raises
  the flip probability of MASKED events (large total route-packet magnitude sum_r |p_{e,r}| but small net effect)
  that are not in the incumbent, and lowers it for the incumbent's events. Cancellation hides these events from
  net-effect search, so they are where an unexplored basin is most likely. All native evaluations stay available
  to phase C.
- Prediction: CF cells on dev improve on average (>= +0.002 over W5-speed); TGN-Reddit CF cells improve vs the
  matched QIEA-TGX+; no CF cell drops by > 0.002.
- Ablation: identical trigger and re-seed, with the masking score replaced by |net single-event effect|.
- Refuted if the CF mean does not exceed W5-speed, or the ablation re-seed does as well.

### W5b - cancellation-aware candidate pool (counterfactual)
- Mechanism: restrict the search to the top-K events by route-packet magnitude max_r |p_{e,r}| (K = max(2 cap, 40)),
  so masked events stay in while events with negligible packets on every route are dropped. Focuses the screened
  QIEA prior and local search and shrinks the surrogate work.
- Prediction: CF fidelity >= W5-speed and TGN-Reddit search time -15%. Ablation: top-K by |net effect|.
- Refuted if fidelity drops > 0.002 on any CF cell, or the |net| pool performs as well.

### W5c - Möbius-completed renormalisation in keep mode (factual, second priority)
- Mechanism: correct the order-2 keep-mode head outputs by ((n_c-1)(n_c-2)/(2 n_c)) * sum_{j in S_c} delta_j
  per context. This is exact only for equal attention weights, and approximate otherwise (no extra model calls).
- Pre-check first: keep-mode rank correlation on random cap-sized sets, binned by kept events per context.
- Prediction: TGAT factual cells improve (>= +0.0003) with no CF change (CF unaffected).
- Ablation: additive scorer with the same dilution.
- Pre-check result (2026-10-23, dev cases and spent-v1 case 019, sets evaluated by the locked search; written before
  the W5c run):
  - TGAT-Reddit factual/existing: MAE 0.52-0.72 -> 0.23-0.36, rank correlation 0.55-0.77 -> 0.82-0.94.
  - Extended to delete mode (around "all kept", d deletions of m own events: + [(m-1)/(m-d) - (m+d-3)/(m-2)] sum delta,
    derived the same way). TGAT CF pre-check: TGAT-Reddit CF/existing 000 MAE 3.37 -> 0.57, rank 0.74 -> 0.99;
    CF/non-existing 000 0.95 -> 0.998; TGAT-Wiki CF/existing 002 0.89 -> 0.92.
  - Rejected for TGN (rank correlation drops, e.g. 0.67 -> -0.38; heads use coupled mask windows).
  - Revised prediction: TGAT factual AND CF cells improve on dev + v1 (TGAT-Reddit factual/existing >= +0.0005;
    no TGAT CF cell drops by > 0.002).

### W5-speed2 - TGN second-order packets over flipped pairs only (engineering; added after the W5 scouts)
- Same sum as the block einsum up to fp order (CPU check: max |difference| 0.0). Prediction: identical answers except
  fp-rounding ties; TGN search time -15% or more vs W5-speed. Refuted if TGN time drops < 10% or a TGN cell moves > 0.002.

### W5e - block-screened phase S (counterfactual, speed; wildcard scout proposal 2, written before its run)
- Mechanism: k=4 screens of 256 observations drawn from the current qubits and packet-scored in one surrogate call;
  each of the next 4 native evaluations takes the argmax of (packet g + current ridge correction) over its own block.
  The packet screen per evaluation is unchanged; the rotation lags by <= 3 steps (0.03 pi).
- Why: TGN-Reddit CF/existing is lost only vs the wall-clock-matched QIEA-TGX+ (v1: +0.58 pp, CI [-0.08, 1.27]); phase S
  costs 29 ms per native forward vs ~10.5 ms for QIEA-TGX+, and the surrogate is launch-bound.
- Prediction: CF fidelity per cell within -0.002 of the parent (dev: W5-speed; spent v1: cgs_final); TGN-Reddit CF
  search time -15% or more; the margin vs the (conservative, cgs_final-budgeted) wc comparator on v1 does not drop.
- Ablation: additive scorer, same k. Refuted if TGN-Reddit CF time drops < 10% or any CF cell drops by > 0.002.

### W5h - bidirectional TGN packet expansion (counterfactual + factual; from the gap diagnosis, written before its run)
- Evidence (dev, plus the spent-v1 gate):
  - The TGN surrogate is exact on empty sets, singletons and within-context pairs (|err| ~1e-6).
  - The search, however, evaluates sets that flip ALL own events of a context, where the order-2 expansion around
    "none flipped" fails: CF dev 002 predicted logit -14.2 vs native +4.3; factual/non-existing dev 000 predicted -19.6
    vs native -4.4.
  - Spent v1: on 24/31 TGN-Reddit CF/existing losers the surrogate prefers our set over the comparator's better set.
- Mechanism: a second expansion around the complement state (as TGAT keep-mode bidir), used for rows flipping
  > half a context's own events. Pre-check on the locked search's evaluated sets:
  - factual/non-existing dev 000: MAE 1.95 -> 0.019, rank correlation 0.23 -> 0.98;
  - CF/existing dev 002: MAE 0.71 -> 0.10, rank correlation 0.22 -> 0.56.
- Prediction:
  - TGN-Reddit CF/existing and factual/non-existing improve on dev + v1 (>= +0.002 each, vs W5e for CF and vs
    W5-speed / cgs_final for factual);
  - the margin vs the wall-clock comparator on v1 TGN-Reddit factual/non-existing becomes positive;
  - no TGN CF cell drops by > 0.002.
- Refuted if neither TGN-Reddit cell improves. Ablation: the additive scorer is unaffected by the expansion (singletons
  are exact either way); the final re-runs the matched ablation.

### Wave-5 results so far (dev + spent v1; written before the W5h2 run)
- W5-speed: confirmed (759/760 identical; TGN-Reddit search time -16% to -18%).
- W5e: time confirmed (TGN CF dev -12% to -19%; v1 vs cgs_final -18% to -40%); fidelity rule violated on dev
  TGAT-Wiki CF/non-existing (-0.0048, CI [-0.012, -0.0001]; v1 +0.0001). Decision: block screening is kept for TGN
  only (where speed matters for the wall-clock comparator; all TGN CF cells within +-0.002) and dropped for TGAT.
- W5h: TGN-Reddit cells up on v1 (CF/existing +0.0059 [+0.0014,+0.0111] vs cgs_final; vs the wall-clock comparator
  +0.0116 [+0.0057,+0.0182]; factual/non-existing vs wc +0.0023 [+0.0008,+0.0043]); TGN-Wiki CF/existing down
  (-0.0211 vs W5e, CI [-0.052,-0.0005]) from two phantom-gain cases (refuted for TGN-Wiki CF).

### W5h2 - exact-zone complement expansion in delete mode (written before its run)
- Diagnosis: W5h's TGN-Wiki failures have contexts with 5-6 of 10 own events deleted. Expanding from the empty
  neighbourhood with 4 events restored predicts phantom gains (027: -2.43 vs native 3.57). Delete-mode complement =
  empty neighbourhood (singular attention state); keep-mode complement = full neighbourhood (regular).
- Rule: delete mode uses the complement expansion only within 2 flips of it (exact); keep mode unchanged (W5h).
- Prediction: on v1 + dev, TGN-Wiki CF/existing returns to within -0.002 of W5e, and TGN-Reddit CF/existing keeps
  >= +0.003 over W5e. Refuted if either fails.

### Wave-5 lock (W5-lock run ce00a3a5; written before the held-out v2 final)
- Lock rule met (no CF cell worse than W5-speed by > 0.002 on dev; the cancellation version beats the additive ablation,
  mean +0.041, CI > 0 in 19/20 dev cells). Locked: CGS-W5 = W5c (TGAT Mobius) + W5h2 (TGN exact-zone complement
  expansion, CF) + W5h (TGN complement expansion, factual) + W5e (block screening) + W5-speed.
- Pre-registered final criterion (unchanged): per cell, ours > every baseline mean; paired query bootstrap 95% CI of
  (ours - best baseline) excludes 0; ours > its additive ablation with CI excluding 0; and the win holds against the
  wall-clock-matched QIEA-TGX+ (budget = CGS-W5's own per-case search time). Evaluated once on split heldout2.

### Note (2026-10-25, correction of the W5e entry above; no change to any locked configuration)
- The W5e entry says block screening was kept for TGN only and dropped for TGAT. That decision was revised after W5c:
  W5c ran TGAT CF with s_block=4 + Mobius, and was >= W5-speed on every TGAT CF dev cell. The locked CGS-W5
  (W5-lock 76aba7b) therefore uses s_block=4 on TGAT CF as well (recorded in the W5c node notes before the lock).

## Wave 6 (after held-out v2 was spent; dev + spent v1 + spent v2; held-out v3 locked before any wave-6 run)

### W6a - empty explanation as a factual candidate (written before its run)
- Evidence (spent v2): both missed cells are Reddit factual/non-existing.
  - TGAT-Reddit: heldout2/046 (N=5, cap 1) carries the whole deficit (-0.0435). Our search used 2 forwards and
    returned a worse singleton, while baselines returned the empty set.
  - TGN-Reddit: empty sets from QIEA variants beat ours on 3 targets (sum 0.0105).
  - Our method never returns size 0.
- Change: natively evaluate the empty set once for factual types (1 of the 500 forwards) and allow size 0 in the
  final selection. The packet scorer and search are unchanged.
- Prediction:
  - TGAT-Reddit factual/non-existing on v2 turns positive vs the best baseline;
  - TGN-Reddit factual/non-existing improves vs qiea_plus_wc;
  - no factual cell drops by more than 0.0005 (dev and v2);
  - CF untouched (flag off).
- Refuted if: any factual cell drops by more than 0.0005, or the TGAT-Reddit deficit does not close.
- Ablation: the additive scorer gets the same candidate.

## Wave 6S - standalone (QIEA-free) cancellation explainer (pre-registered 2026-10-25, before any standalone run)

### Goal and definitions
- The user's new goal: a standalone explainer whose search uses no QIEA-TGX(+) component. Excluded: qubits, rotation,
  hop-aware observation (`_observe`), the QIEA-prior Banzhaf (`_banzhaf_prior`/`_phase_s`), phase P / screened_plus.py,
  and any other explainer's search, outputs or checkpoints.
- Allowed: the packet scorer with the wave-5 refinements and the online ridge, hop-canonical sets, generic graph rules,
  the empty factual candidate, and searches of our own design.
- CGS-W6 (QIEA-based reference) = CGS-W5 + W6a (empty factual candidate). W6b (block-screened phase P) is not part of it
  and was not run.

### Development evaluation (fixed for all standalone candidates)
- Ours: spent held-out v2 (split heldout2; 100 targets per cell), all 16 cells at phi=0.2 plus CF/existing phi=0.1.
  - Comparators: baselines and the wall-clock-matched QIEA-TGX+ from run 1efd2a62, with the TGN-Wiki CF/existing
    comparator from re-run 2d7ec644.
  - CGS-W6 = CGS-W5 records from 1efd2a62 for CF, and W6a records for factual.
- Matched additive ablation: dev split (30-50 targets per cell).
- Caveat: the v2 wall-clock comparator budgets are CGS-W5's search times. If a standalone candidate is slower, the
  comparison is not conservative, and per-case times are reported.

### Lock rule for the standalone method (pre-registered)
Lock a standalone candidate only if ALL hold:
1. In every CF cell (8 at phi=0.2 + 4 CF/existing at phi=0.1) on spent v2, it beats the best baseline with paired
   CI > 0.
2. On dev, it beats its additive ablation on average (mean of per-cell differences > 0).
3. In no CF cell on spent v2 is it worse than CGS-W6 by more than 0.002.
4. The independence & novelty verifier returns PASS on its commit.

Further rules:
- Factual cells are reported, but they do not block the lock (counterfactual first).
- Time box: about one day of compute (2 dev rounds). If no candidate meets the rule, the standalone method is recorded
  as rejected with its dev results, and v3 runs CGS-W6 alone.
- If several candidates meet it, lock the one with the highest mean CF margin over the best baseline on spent v2. This
  is decided before v3.

### Lock rule for CGS-W6 (pre-registered before the W6a results)
- Lock CGS-W6 if no factual cell is worse than CGS-W5 by more than 0.0005 on dev and on spent v2, and W6a beats its
  additive ablation on average over the dev factual cells.
- CF is identical by construction (allow_empty is off for CF).

### Final
- ONE v3 final on split heldout3. It evaluates CGS-W6 and the locked standalone method (if any) on the same targets,
  with shared baselines.
- Each method gets its own additive ablations, t500 variants, wall-clock-matched QIEA-TGX+ (one per method, with that
  method's own per-target times) and phi sweep.
- Both methods are reported regardless of outcome.

### S1 - standalone CGS-ABC with the wave-5 scorer (written before its run)
- Mechanism:
  - A: packet beam pool (scorer-ranked sets built from single additions and synergy/group blocks); the top 20 pool sets
    are evaluated natively.
  - B: scorer-pruned native greedy.
  - C: local search with add/remove/swap/block moves around the 3 best native incumbents, plus the pool.
  - The packet scorer and ridge correction decide every native evaluation.
- Prediction:
  - With the wave-5 scorer, S1 beats the best baseline with CI > 0 in all 12 CF comparisons on spent v2.
  - It is within 0.002 of CGS-W6 in every CF cell.
  - Weakest expected cells: TGAT-Reddit CF/non-existing and factual/existing, which S1 lost in round 1 with the old
    scorer.
- Refuted if any CF cell fails the lock rule.
- Ablation: the same search with the additive scorer.

### S2 - packet-screened cross-entropy search (standalone; written before its run)
- Mechanism (phase E):
  - A Gumbel-top-k distribution over events, with logits initialised from a packet Banzhaf value over OUR uniform
    contexts.
  - Each of 350 native evaluations is the packet(+ridge)-best of 256 fresh draws (half at the cap, half uniform sizes).
  - Every 25 evaluations, a cross-entropy update toward the event frequencies of the top 10% native sets (smoothing 0.5).
  - Then phase C local search.
  - Cancellation enters through the packet Banzhaf prior (context-dependent gains) and the packet screen of every
    native evaluation.
- Why it should help over S1: S1's beam/greedy is deterministic and can miss basins ("better set never proposed"),
  whereas phase E samples diverse sets and concentrates on native elites.
- Prediction:
  - Lock rule met: all 12 CF comparisons on spent v2 have CI > 0 vs the best baseline, and S2 is within 0.002 of
    CGS-W6 in every CF cell.
  - S2 >= S1 on TGAT-Reddit CF cells.
- Refuted if it fails the lock rule.
- Ablation: the same search with the additive scorer (its Banzhaf prior reduces to single gains).

### Amendment (2026-10-25, before any standalone result was seen): the QIEA-based method is no longer pursued
- User decision: the QIEA-based line (CGS-W5 / CGS-W6) is dropped. W6a's run (66a7683b) was cancelled before completion,
  and CGS-W6 is neither locked nor evaluated on v3.
- The v3 final, if any, evaluates the locked STANDALONE method only (with its own ablations, t500 variants,
  wall-clock-matched QIEA-TGX+ and phi sweep).
- Standalone lock rule: conditions 1 (CI > 0 vs the best baseline in all 12 CF comparisons on spent v2), 2 (beats its
  additive ablation on average on dev) and 4 (independence & novelty verifier PASS) are unchanged.
- Condition 3 (no CF cell worse than CGS-W6 by more than 0.002) no longer blocks the lock. The CGS-W5 records on
  spent v2 (run 1efd2a62) are reported as a reference only.
- Time box unchanged (about one day of compute). If no standalone candidate meets the rule, it is recorded as rejected
  and no v3 final is run.
- The empty factual candidate (allow_empty) is QIEA-free and stays part of the standalone configurations.

### S2 design update (2026-10-25, before its run; supersedes the S2 mechanism above)
- Following the wildcard scout (proposals 1 + 3). Its evidence from the spent-v2 records:
  - Losses are different basins (Jaccard 0.24-0.48 with QIEA+wc).
  - Masked events are about 3x enriched in winning CF answers.
  - The add-only block moves are dead at the cap, where 45-99% of CF answers sit.
- Phase E:
  - Initial logits = z(packet Banzhaf over our uniform contexts) + 0.5 z(packet cancellation index).
  - Per round: 2048 Gumbel-top-k draws, 25% seeded with packet-synergy/group blocks; packet(+ridge) screen; 8 native
    evaluations under a Jaccard < 0.7 diversity filter.
  - Elite update of the logits and the size distribution (native top 10% + top-32 screened draws at weight 0.25,
    smoothing 0.3); 400 forwards.
  - Exhaustive screening when there are <= 150k candidate sets.
- Phase C adds at-cap block-swap (drop the lowest packet-marginal members) and 2-step ejection moves.
- Prediction, lock rule and refutation as before.
- Ablation: the same search with the additive scorer and masking index 0.
- Cost: CPU profile on TGAT-Reddit CF/non dev 000 was setup 6 s, E 20 s, C 8-11 s (GPU several times faster). Search
  time is reported, because on v2 the wall-clock comparator was budgeted by CGS-W5's times.

### Amendment 2 (2026-10-25 17:05, before any standalone result was seen): lock condition 3 restored as blocking
- The user's restated goal keeps "no counterfactual cell is more than 0.002 worse than CGS-W5/W6" as a BLOCKING lock
  condition. This replaces the previous amendment's "reference only". The CGS-W5/W6 CF records (identical on CF) on
  spent v2 are run 1efd2a62, with re-run 2d7ec644 for the TGN-Wiki CF/existing comparator.
- The other conditions are unchanged:
  - 1: CI > 0 vs the best baseline in all 12 CF comparisons on spent v2;
  - 2: beats the additive ablation on average on dev;
  - 4: independence & novelty verifier PASS.
- Also required before any lock: the move into the dedicated module, with a recorded equivalence check (on a child
  node of the candidate).
- Final: ONE v3 final for the locked standalone method only, from the module, under its own variant name.
- If no candidate meets the rules within the time box, the line is recorded as rejected, and the user is asked how to
  proceed before v3 is spent.
- The runs of S1 (7875ab32) and S2 (9ecd7f97) were cancelled externally through the dashboard; both nodes are
  relaunched (S1 resumes from its complete shards).

### S1 result (run a4ffa2fa; recorded 2026-10-25 before S3 was designed): not locked
- Condition 1: 10/12 CF comparisons with CI > 0 vs the best baseline. Fails: tgat_reddit cf_non (+0.0142
  [-0.0045, +0.0348]) and tgn_reddit cf_ex phi=0.1 (-0.0017).
- Condition 2: passes (16/16 dev cells, mean +0.054).
- Condition 3: fails in 8/12 CF cells (worst: tgat_reddit cf_non -0.039 vs CGS-W5).
- Factual: CI > 0 vs the best baseline in 8/8.

### Round-2 scouts (2026-10-25; development data only)
- Failure analyst (S1 vs CGS-W5 on spent v2, records only):
  - 65% of the CF deficit is "better set never proposed" (different basins at the cap, S1 stagnant);
  - 14% is the TGN 1-hop layer (CGS-W5's winning sets are 1-hop heavy, out of small 1-hop subspaces);
  - 12% is budget, 9% set size;
  - scorer mis-ranking of proposed sets is about 0%.
- Wildcard: the order-2 packets are inexact at the cap on TGAT (MAE 0.17-0.66 logits). Every lower context has at
  most K = 10 own events and no backfill, so all own-event subsets can be tabulated exactly.
- Literature: Hamming trust regions with restarts (CASMOPOLITAN 2102.07188), MCBO (2306.09803), BruSLeAttack
  (2404.05311); novelty checks in LIT_NOTES.md.

### S3 - exact per-context packet tables + 1-hop layer screen (standalone module; written before its run)
- Mechanism (on S2's search: phase E 400 forwards, then phase C with at-cap moves):
  1. **Exact packets.** Per lower context, tabulate the head outputs of every own-event subset (<= 2^10; for TGN per
     mask window). This is the all-order packet decomposition; its Mobius transform gives the signed packets of every
     order. The surrogate is then exact for any set.
     - Dev check (tools/check_exact.py, dev split): max |err| vs native is 3.5e-6 logits (TGAT-Wiki) and 5.7e-6
       (TGN-Wiki), against up to 0.065 / 0.60 for the order-2 packets.
     - Every screen, move and phase-H choice is then ranked by the exact route composition.
  2. **Phase H (1-hop layer screen).** If the 1-hop-only sets of the largest sizes <= min(cap, n1) number at most 30k,
     score them all and natively evaluate the 8 best (Jaccard < 0.7).
     - Justification from the model's computation: a 1-hop event is a root's top-layer slot, and flipping it moves
       the slot and its whole lower context. The top-layer softmax over slots and, for TGN, the head/mask-window
       coupling act across this layer.
     - This is an exhaustive enumeration screened by the packets. It has no sampling order and no 2-hop
       conditioning, so it is not QIEA's hop-aware observation.
- Also tried on dev, not included:
  - ruin-and-recreate candidates in phase C (c_lns 256, with or without 100 forwards moved from E to C): identical
    objectives on 12/12 TGN-Wiki CF/non dev cases.
- Dev evidence (dev split, CPU, first 12 dev cases per cell; objective converted to fidelity):
  - TGAT-Wiki CF/non: S2+exact+H +0.0014 vs S2 (4/8/0); CGS-W5 +0.0008 vs S2.
  - TGN-Wiki CF/non: +0.019 vs S2 (6/6/0); CGS-W5 +0.002 vs S2. CGS-W5 still wins 3/12 cases (small margins).
  - TGN-Wiki CF/ex: +0.006 vs S2 (5/7/0), +0.016 vs S1 (no matching CGS-W5 dev records for this pool).
  - Exact alone (without H) was worse than S2 on 1 of 4 TGAT-Wiki cases; the change in search trajectory is not
    monotone.
- Prediction:
  - Lock conditions 1-3 are met on spent v2: CI > 0 vs the best baseline in 12/12 CF comparisons, and no CF cell more
    than 0.002 below CGS-W5.
  - It beats its additive ablation on average on dev.
  - Weakest expected cells: tgat_reddit cf_non and tgn_reddit cf_ex phi=0.1, neither tested on dev because Reddit did
    not fit in RAM next to S2's run.
- Refuted if any CF cell fails the lock rule.
- Ablation: cgs_s3_additive, the same search (H/E/C) with the additive scorer.
- Module: S3 runs from bench/standalone (method: standalone). Task 1 is the module-move equivalence check.
- Cost: S2 took about 15-16 s per case on GPU on TGAT-Reddit (CGS-W5: 11 s), so the v2 wall-clock comparison (budgeted
  by CGS-W5's times) is not conservative for S2/S3. Per-case times are reported.

### S2 result (run d1756536, stopped early as partial on 2026-10-26 00:16): rejected
- Cancelled during task 1 after 190/320 jobs. CF fidelity was taken from the explain records with
  tools/record_fidelity.py (max |record - replay| = 2.3e-6 on 1760 CGS-W5 cases).
- Rule 3 fails:
  - tgat_reddit cf_non: -0.0044 [-0.0081, -0.0013] vs CGS-W5;
  - tgn_reddit cf_ex: -0.0030 [-0.0083, +0.0001].
- Rule 1 fails: tgn_reddit cf_ex is +0.0028 [-0.0035, +0.0084] vs qiea_plus.
- Full table: in the S2 node notes.
- Speed: about 15-16 s/case search time on both Reddit settings (CGS-W5: 11 s).
  - The ~120 s/case wall time on TGN-Reddit CF/existing came from memory pressure: the RAM guard paused workers at
    5-6 GB free, and pages were swapped.

### Amendment 3 (2026-10-26, user request, written before any S3 result): stricter speed check in the lock rule
A standalone candidate is locked only if conditions 1-4 hold AND:
5. **Speed.**
   - Report the candidate's mean per-case search time (explain records' `search_seconds`) against CGS-W5's, per cell,
     on spent v2.
   - Run a development wall-clock comparator `qiea_plus_wc_own` in the candidate's own run: QIEA-TGX+ restarted
     within the CANDIDATE's own per-case search time (not CGS-W5's), on spent v2. It covers all 12 CF comparisons
     (8 cells at phi=0.2 + 4 CF/existing at phi=0.1).
   - The candidate must beat it with paired CI > 0 in every CF comparison where it is slower than CGS-W5, and in all
     six Reddit CF comparisons regardless of speed. Every cell is reported.
- Speed changes that can change answers each get their own CF check (no CF cell worse by more than 0.002).
- Answer-identical speedups are verified on dev cases (same objective, set, best index and surrogate-call count) and
  recorded in DEV_LOG.md.
- Evaluation: tools/standalone_eval.py, conditions 1-3 and 5. Condition 4 is the independence & novelty verifier.

### S3 design update (2026-10-26, before its run; supersedes the S3 mechanism above)
- Why: GPU dev checks on Reddit, dev split only, first 16 dev cases per cell. Fidelity differences come from the
  objectives (tools/dev_tune.py).
  - TGAT-Reddit CF/non: S3 as first designed (exact + H) is +0.0103 vs S2, but -0.0043 vs CGS-W5.
  - Slower or broader cross-entropy updates (e_smooth 0.1, e_clip 0.1) and 4096 draws per round were within +-0.0013.
- Added **phase L**, packet local search to convergence:
  - after phase E, start from the 6 best natively evaluated sets that are Jaccard < 0.5 apart;
  - repeatedly take the packet-best add / remove / swap / synergy-block / at-cap block-swap / ejection move while it
    improves the predicted objective, with no native forward per step;
  - evaluate each local optimum natively; phase C then continues.
  - Cancellation enters through the exact all-order packet composition, which ranks every move, and through the
    synergy blocks. With exact tables the predicted objective is the model's own.
- Dev evidence for phase L (6 starts, Jaccard 0.5), against S3 without L:

  | cell | S3+L vs S3 (W/T/L) | CGS-W5 vs S3 | s/case S3+L | s/case CGS-W5 |
  |---|---|---|---|---|
  | TGAT-Reddit CF/non | +0.0090 (9/7/0) | +0.0043 | 9.2 | 11.9 |
  | TGAT-Reddit CF/ex | +0.00001 (5/11/0) | -0.00004 | 9.1 | 11.9 |
  | TGN-Reddit CF/non | +0.0158 (4/12/0) | -0.0039 | 9.1 | 12.1 |
  | TGN-Reddit CF/ex | +0.0049 (6/9/1) | (no matching dev records) | 7.7 | |

  - S3+L times are single-process GPU. CGS-W5's are from its own run with 2 workers.
  - 3 starts (Jaccard 0.7) gave +0.0071 on TGAT-Reddit CF/non; 10 starts gave +0.0098 but cost 10.9 s.
- **Answer-identical speedups** (checked on 9 dev cases: same objective, set, best index and surrogate-call count):
  - phase-E Jaccard filter vectorised in blocks;
  - one argsort plus an inverse permutation in Gumbel-top-k;
  - float32 BLAS in canon.
  - They cut S3 wall time by 35-45% on Reddit; see DEV_LOG.
- Configuration (cgs_s3): `phases HELC, exact 1, canon 1, c_capswap 1, l_capswap 1, l_starts 6, l_jaccard 0.5`;
  factual adds `density_feats 1, allow_empty 1`. Ablation cgs_s3_additive: the same with the additive scorer.
- Prediction:
  - Lock conditions 1-3 hold: CI > 0 vs the best baseline in 12/12 CF comparisons; no CF cell more than 0.002 below
    CGS-W5.
  - Condition 5 (Amendment 3) holds: CI > 0 vs the own-time QIEA-TGX+ in every binding CF comparison.
  - The additive ablation is beaten on average on dev.
  - Riskiest: the CF/existing cells, where margins over QIEA-TGX+ were only +0.0008 to +0.003 on v2 (S1/S2).
- Refuted if any CF condition fails.
- Also tried on dev and not used:
  - ruin-and-recreate moves (no effect);
  - e_smooth 0.1, e_clip 0.1, e_draws 4096 (noise-level);
  - 3 and 10 phase-L starts (see above).
