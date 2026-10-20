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
