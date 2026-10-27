# Development log (dev cases only; every variant tried is recorded)

Fidelity in probability units, phi=0.2 unless noted. "floor" = protocol-compliant
(<= floor(phi*|Ec|)); GreeDy/PGExplainer natively use round(phi*|Ec|).

## 2026-10-20 local checks (in-process replay, not orx runs)

| id | cell | n dev | ours | ablation (additive) | QIEA native | QIEA+ | GreeDy round / floor | notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| v1 | tgat_wiki cf_existed | 10 | 0.5875 | 0.5410 | 0.5878 | 0.5882 | 0.6069 / 0.5896 | first-order packets, beam W=32 + pair blocks, ridge-corrected local search; 15 s/case |

v1 diagnosis: GreeDy exceeds the floor cap in 4/10 cases (round). Surrogate rank correlation on
evaluated (large) sets is poor in some cases (rho -0.34..0.95): TGAT root self-contexts absorb many
1-hop deletions, where first-order superposition is weakest.
| v2 | tgat_wiki cf_existed | 10 | 0.5922 | 0.5678 | 0.5878 | 0.5882 | 0.6069 / 0.5896 | 2nd-order packets; phases A (beam pool) + B (surrogate-pruned native greedy) + C (local search); W/T/L vs GreeDy-floor 4/6/0; 5.5 s/case after caching |
| v2 | tgn_wiki cf_existed | 10 | 0.5133 | 0.3002 | 0.5068 | 0.4951 | 0.3183 / 0.3157 | first-order TGN packets (mask-routed); vs QIEA native 6/1/3; QIEA Plus-base 0.4830 |
| v2+groups | tgat_wiki cf_existed | 10 | 0.5951 | - | 0.5878 | 0.5882 | 0.6069 / 0.5896 | + redundancy group blocks, ablation pair ties broken by pair objective |
| SC | tgat_wiki cf_existed | 10 | 0.5943 | 0.5947 | 0.5878 | 0.5882 | 0.6069 / 0.5896 | phase S (screened QIEA prior, packet-Banzhaf init, 350 evals) + C; additive ablation equal here |

Surrogate accuracy (random cap-sized sets, 8 dev cases): TGAT CF order1 rho .968/.974 (wiki/reddit) -> order2 .995/.997;
TGAT factual keep order1 .916 -> order2 .895 (no gain); TGN wiki CF order1 .965 -> order2 .981, factual .951 -> .974.

## TempME / TGNNSHAP feasibility (2026-10-20)
- TempME (sources/TempME): explainer training/evaluation `torch.load`s whole pickled base models produced by
  its own `learn_base.py` (its TGAT/TGN implementations) and needs a trained motif explainer; it cannot load the
  shared QIEA-TGX state-dict checkpoints. Not run (no native interface for the shared models).
- TGNNSHAP (sources/TGNNSHAP, ShapleyExplainerEvents): KernelSHAP over events of DyGLib models with mean
  imputation of missing events (not the protocol's preserve-list deletion). Running it on the QIEA models needs a
  non-native adapter that changes its value function. Not run.

## Root dev baselines (run 4b2d0656, replayed on CPU)
Best protocol-compliant baseline per cell on dev is a QIEA variant almost everywhere (QIEA-TGX+, Plus-base QIEA
or native QIEA); GreeDy-floor only in TGAT-Wiki CF. T-GNNExplainer (10 dev cases/cell) is far below everywhere.

## Round 1 (orx runs; fresh-process CPU replay; dev only)
Win test = mean > best protocol-compliant full-coverage baseline on common cases, paired query bootstrap
95% CI (10k) excludes 0, and > matched additive ablation.

| node / run | variant | result |
|---|---|---|
| CGS-ABC / 3a59ee5a | cgs_packets (beam pool + pruned greedy + local search) | killed by desktop crash after TGAT cells; TGAT-Reddit (unreplayed): CF/ex 0.9129 vs QIEA+ 0.9122, CF/non 0.8183 vs 0.8436 (loses), fac/ex 0.0322 vs 0.0372 (loses 28/30), fac/non 0.1204 vs 0.1200. Not resumed (dominated by SC on the same cells). |
| CGS-SC / 610eb5f7 | cgs_sc (phase S screened QIEA prior + Banzhaf init + phase C local search) | passes 11/16 phi=0.2 cells + 4/4 CF/existing phi=0.1. Fails TGAT fac x4 (margins -0.0009..+0.0007, CIs touch 0 or negative) and TGN-Reddit fac/non (-0.0003). Ablation below ours in all 20 cells. ROUND-1 WINNER. |

CGS-SC per-cell (phi=0.2; d = ours - best baseline, CI): TGAT-Reddit CF/ex +0.0009 [+0.0001,+0.0020]; CF/non +0.0268
[+0.0108,+0.0467]; fac/ex -0.0009 [-0.0018,-0.0001]; fac/non +0.0002 [-0.0000,+0.0005]. TGAT-Wiki CF/ex +0.0039
[+0.0011,+0.0083]; CF/non +0.0274 [+0.0164,+0.0405]; fac/ex +0.0005 [-0.0007,+0.0014]; fac/non +0.0007 [-0.0000,+0.0018].
TGN-Reddit CF/ex +0.0170 [+0.0039,+0.0363]; CF/non +0.0326 [+0.0130,+0.0600]; fac/ex +0.0022 [+0.0014,+0.0033]; fac/non
-0.0003 [-0.0025,+0.0012]. TGN-Wiki CF/ex +0.0571 [+0.0304,+0.0894]; CF/non +0.0595 [+0.0230,+0.1062] (n=29); fac/ex
+0.0035 [+0.0004,+0.0079]; fac/non +0.0102 [+0.0047,+0.0175] (n=29). phi=0.1 CF/ex: +0.0029, +0.0077, +0.0064, +0.0346
(TGAT-R, TGAT-W, TGN-R, TGN-W), all CIs > 0. Seconds/case (ours vs QIEA+): 17.5/51.9, 10.5/7.2, 18.2/7.0, 8.0/4.6.
Harness: 2 dev cases missing for baselines on GPU (p_full drift 1.04e-6 > 1e-6 assert; greedy returned-set match
tolerance 1e-6) -> tolerances to fix before the final run.

## Waves 2-4 (orx runs; fresh-process CPU replay; dev only). Every variant tried is listed.
| wave | node / run | change | dev outcome |
|---|---|---|---|
| 2 | CGS-SC-bidir / 5e1153aa | TGAT keep-mode bidirectional packets | +0.00024 over SC on TGAT factual; 3 marginal new dev cells (TGAT fac) |
| 2 | CGS-SC-density / d4732c79 (cancelled: Smart App Control), 6ebc5062 | keep-mode per-context density residual | +0.00026 over SC on 8 factual cells; no new cell |
| 2 | CGS-SC-canon / 27099094 | hop-canonical sets (exact no-op stripping, verified 0.0 diff) | +0.00017 over SC on 20 cells, 25-35% faster; no new cell |
| 2 | CGS-P / 1a54d1af | packet-screened QIEA-TGX+ dynamics (phase P) | worse on CF (-0.0045 TGAT CF/non), better on hard factual cells; NEW: TGN-R fac/non |
| 3 | W3 base / fc8a5aa6 | canon+bidir+density (S), factual cells | +0.0002 over canon; TGN-R fac/non lost |
| 3 | W3 base-P / 4737f388 | canon+bidir+density (P), factual cells | factual winner: 6/8 factual cells; TGAT-R fac/ex +0.0001 (CI incl. 0) |
| 3 | W3b (S base) / fc178e4c | diverse incumbents | cancelled within a minute (superseded by P base) |
| 3 | W3b-P / 2de083dc | diverse phase-C incumbents | +0.00005; no effect |
| 3 | W3c-P / eec9cc33 | exhaustive 1-move sweep | identical in 237/240 cases; no effect |
| 4 | W4a / ede0ff0d | two independent phase-P runs | -0.00008 (TGAT-R fac/ex -0.0004); refuted |
| 4 | W4b / 6b101cd3 | longer phase P (450 forwards) | +0.00001; no effect. Waves 3 and 4 won no new dev cell -> lock |
| - | Dev check / 92b8eeea (invalid), f79183ab | wall-clock-matched QIEA-TGX+ | 92b8eeea restarts replayed run 0 (official EA reseeds numpy with a constant); repaired f79183ab: vs genuine restarts our lock candidate holds 18/20 cell-configs; fails TGN-R CF/non (+0.018, CI -0.002..+0.044) and TGN-R fac/non (+0.0003) |
| - | Speed (no run) | TGN head-matched gather (bit-identical, -14% per call) | folded into the locked method; dense 2nd-order variant slower, unused |

Locked method (CGS-final): CF types = canon config (phases S+C, canon); factual types = W3 base-P config (phases P+C,
canon, bidir, density); fast_tgn gather. Dev status of the lock candidate (CF from canon run, factual from W3 base-P):
14/16 phi=0.2 cells + 4/4 CF/existing phi=0.1 cells pass vs native baselines and the ablation. Failing on dev: TGAT-R
fac/existed (+0.0001, CI includes 0) and TGAT-R fac/non-existed (beats all baselines, ablation CI includes 0;
saturated). Versus the wall-clock-matched QIEA-TGX+ two more fail on dev (TGN-R CF/non, TGN-R fac/non).

## Wave 5 (after held-out v1 was spent; dev + spent v1; CF first)

Scouts:
- literature (pre-W5);
- wildcard: speed / quality at equal wall-clock;
- failure analyst: spent v1 + dev; the gate found that the scorer ranked sets wrongly in 24/31 TGN-Reddit
  CF/existing losers.
Gap diagnosis: the TGN surrogate is exact where designed, but evaluated sets flip all of a context's own events
(phantom gains of up to ~18 logit).

| Node | Change | Result (dev; spent v1) |
|---|---|---|
| W5-speed | batched Banzhaf, caches | 759/760 identical; TGN-Reddit -16% to -18% time (confirmed) |
| W5e | block-screened phase S (k=4) | TGN CF -12% to -19% time; TGAT-Wiki CF/non dev -0.0048 (rule violated); v1 neutral |
| W5h | TGN complement expansion (> half rule) | TGN-Reddit up (v1 CF/existing vs wc +0.0116; factual/non vs wc +0.0023); TGN-Wiki CF/existing -0.021 (phantoms) |
| W5h2 | exact-zone rule in delete mode | confirmed: TGN-Wiki restored, TGN-Reddit CF/existing +0.0061 vs W5e on v1 |
| W5c | TGAT Mobius completion (keep + delete) | confirmed: all TGAT cells >= parent; v1 TGAT-Reddit factual/existing +0.0011 |
| W5a, W5b, W5f, W5g | re-seed / top-K pool / delete density / slot moves | not run (evidence against, or superseded by the scorer fixes) |
| W5-speed2 | flipped-pair TGN second order | CPU exact; GPU check after the lock |
| Rejected in pre-checks | TGAT delete-mode complement expansion; TGN Mobius completion | surrogate worse on recorded sets |

Stacked method CGS-W5 (W5-lock) on spent v1, per component:
- every phi=0.2 cell beats the best baseline and the conservative wall-clock comparator with CI > 0;
- the matched ablations on v1 are not run (dev only), so this is not a claim.

## Wave-5 final (held-out v2) and wave-6 start

- **Final on v2** (run 1efd2a62): 14/16 + 4/4; all CF cells won.
  - Not won: TGAT-Reddit factual/non-existing (-0.0003 vs QIEA-TGX native) and TGN-Reddit factual/non-existing
    (CI vs the wall-clock comparator -0.00004).
- **Comparator re-run for TGN-Wiki CF/existing** (run 2d7ec644, co-load repair): still a win (+0.0221). Verifier PASS on
  the amended claim.
- **Cause of both misses:** our search never returns the empty factual explanation, which the protocol allows; QIEA
  variants return it 72 times.
  - TGAT-Reddit heldout2/046 (N=5, cap 1) carries the whole deficit.
  - In TGN-Reddit, an empty set beats ours on 3 targets.
- **Next:** held-out v3 is built and locked, then wave 6 (empty-explanation candidate for factual types).

## 2026-10-25 - Wave 6S round 2 (development data: dev split + spent v2)
- **S1 (run a4ffa2fa)** is not locked: 10/12 CF CI > 0 vs the best baseline; 8/12 CF cells more than 0.002 below
  CGS-W5; ablation 16/16; factual 8/8 (tools/standalone_eval.py).
- **Exact per-context packet tables** (tools/check_exact.py, CPU, dev split, 40 random sets per case: half at the cap,
  half of random size):
  - TGAT-Wiki CF/non (3 cases): max |err| 3.5e-6 logits (order 2: 0.065).
  - TGN-Wiki CF/ex (3 cases): max |err| 3.8e-6 (order 2: 0.089).
  - TGN-Wiki fac/non (2 cases): max |err| 5.7e-6 (order 2: 0.60).
  - Table build on CPU: 0.5-0.9 s (TGAT) and 1.7-6.3 s (TGN).
- **Dev tuning** (tools/dev_tune.py, CPU, first 12 dev cases per cell): see HYPOTHESES.md, S3.
  - S2+exact+H beats S2 and CGS-W5 on TGAT-Wiki and TGN-Wiki CF/non.
  - Ruin-and-recreate moves: no effect.
- **CPU dev tests next to the GPU run slow it down:** S2's RAM guard (6 GB) paused its workers. No further tests run
  next to a GPU run.

## 2026-10-26 - Speed profile and S3 design update (development data only)
- **S2 slowness on TGN-Reddit CF/existing (run d1756536)** came from memory pressure, not search:
  - free RAM was 5.0-6.4 GB, at the 6 GB guard, so workers waited between cases. Job wall times were 150-1668 s per
    5 cases.
  - per-case method times were 29-57 s under paging, against 14.5-15.2 s once 15 GB were free.
- **GPU profile, single process, S2 config, TGN-Reddit CF/ex dev:** 8.7-14.3 s/case.
  - natives: 2.8 s;
  - phase-E Jaccard filter: 2.0 s;
  - surrogate: 1.5 s, including 1.0 s in torch.nonzero GPU syncs;
  - canon: 0.5 s; sampling: 0.6 s.
- **S3 config (exact + H):** 8.2-12.9 s/case.
  - exact tables cut surrogate time to 0.4 s;
  - phase H costs about 0.33 s;
  - the exact tables are built once per case and reused by every draw;
  - the surrogate is batched on GPU (chunk 2048).
- **Answer-identical speedups** (vectorised Jaccard filter, inverse-permutation ranks, float32 canon):
  - identical objective, explanation, best index and surrogate calls on 9 dev cases (TGN-Reddit CF/ex, TGAT-Reddit
    CF/non, TGN-Wiki fac/non);
  - wall time: TGN-Reddit 7.7-12.0 -> 5.1-7.3 s, TGAT-Reddit 9.6-15.2 -> 6.9-8.9 s.
  - What remains is mostly the 500 native forwards (about 9 ms each on TGAT-Reddit) and GPU syncs.
- **Dev tuning of S3 (GPU, first 16 dev cases per cell):** see HYPOTHESES.md, "S3 design update". Phase L added.
