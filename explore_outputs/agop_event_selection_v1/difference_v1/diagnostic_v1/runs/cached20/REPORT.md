# Does AGOP change predict native event-removal effects?

Cached descriptive diagnostic: 20 already-inspected Wikipedia/TGAT queries, 8-event panels, unchanged background. No training or new native predictions.

For each retained state S, rank events by ||M_S-M_(S-i)||_F and compare against |f(S)-f(S-i)|. Correlations are computed within states, averaged within queries, then bootstrapped by query.

| Retained events | States | AGOP-change Spearman [95% interval] | RMS-gradient Spearman | Paired difference [95% interval] |
|---|---:|---:|---:|---:|
| 8 | 20 | 0.682 [0.580, 0.780] | 0.661 | 0.021 [-0.025, 0.069] |
| 6 | 560 | 0.692 [0.634, 0.750] | 0.710 | -0.018 [-0.051, 0.014] |
| 4 | 1400 | 0.726 [0.658, 0.785] | 0.739 | -0.014 [-0.053, 0.019] |

![Per-query correlations](diagnostic.png)

| Retained events | Regret: remove smallest AGOP-change | Regret: remove smallest RMS gradient | Forced-row fraction of squared AGOP change |
|---|---:|---:|---:|
| 8 | 0.0208 | 0.0271 | 56.0% |
| 6 | 0.0359 | 0.0305 | 60.5% |
| 4 | 0.0342 | 0.0297 | 67.4% |

Regret compares a one-event removal against the best actual removal in the same state. The forced-row fraction measures how much matrix change follows directly from zeroing the removed coordinate; the remainder is changes in retained coordinates.

## Recorded greedy-objective choices

Across 120 steps, full-reference matrix-distance scores had mean query-averaged correlation 0.431 with candidate total prediction errors. The chosen removal was best among its available proposals in 41/120 steps. Mean one-step regret was 0.1116 logit.

This is a direct check of proposal ranking by the existing objective, not a new oracle-assisted selector. Local event-change scores above and full-reference greedy scores here have different reference matrices and different target effects.

## Controlled examples

Positive linear f=4b0+2b1+b2 has correctly ordered scores and a zero-score irrelevant coordinate.
For opposing linear f=4b0-4b1+b2, retaining the highest matrix-change event alone gives error 3.0; retaining b2 gives error 0. Accurate single-event rankings need not produce good subsets.
For f=10b0(1-b1)+b2 at the all-present history, removing b0 changes the output by 0 but has score 1.000; removing b2 changes it by 1 but has score 0.167. Averaging sensitivities over other histories can reverse the local importance ranking.
Negating the function preserves all AGOPs and scores while reversing signed removal effects. This demonstrates sign blindness only; the absolute effects stay unchanged.

## Scope and audit

Analyzed 9120 event-state observations. Undefined correlations: AGOP change 0, RMS gradient 0; zero matrix changes 0. Undefined correlations were excluded with per-query counts retained.
Computed 4380 aligned matrices, 70080 expectation gradients for their estimation, and 1980 extra boundary-gradient consistency checks; zero new native predictions.
Parent hashes and passing native audits are verified. Recomputed full matrices and original event scores agree with previous artifacts. Binary-boundary gradients equal native leave-one-out effects as an algebraic consistency check, not as an independent prediction baseline. Raw ledgers, toy outputs, source lock, PNG and PDF are retained.
Bootstrap intervals describe these reused development queries. They do not establish cross-model or independent-target generalization or uniquely identify a cause of selector failure. No score tuning or new selector was performed.
