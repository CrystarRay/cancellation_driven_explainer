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
