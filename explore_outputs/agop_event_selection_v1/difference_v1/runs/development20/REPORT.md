# Difference-of-AGOP event selection: development result

**Fresh-target signal criterion: not met.** This is a new selector evaluated on the already-inspected 20-query Wikipedia/TGAT development panel.

The selector preserves the original full-history gate AGOP: at each step it removes the event minimizing the Frobenius distance between the original matrix and the candidate retained-history matrix. The reference remains fixed across steps.

For retained indicator s, F_s(m)=F(s*m), g_s=s*grad F(s*m), and M_s=mean(g_s*g_s^T), with the same 16 contexts and 8 aligned coordinates. Removed coordinates have zero derivatives. F is the stochastic-history expected logit, not unsmoothed TGAT autograd.

## Native prediction error

Mean absolute deviation from the full-history logit; lower is better.

| Method | Keep 2/8 | Keep 4/8 | Keep 6/8 |
|---|---:|---:|---:|
| random | 1.00900 | 0.69466 | 0.38971 |
| recent | 0.52298 | 0.44200 | 0.22529 |
| gradient_abs | 0.34029 | 0.15220 | 0.06859 |
| gradient_joint | 0.25342 | 0.10699 | 0.04785 |
| agop_diag | 0.22866 | 0.13166 | 0.08244 |
| agop_full | 0.19706 | 0.11557 | 0.08617 |
| agop_rank2 | 0.21036 | 0.13665 | 0.09490 |
| delta_single_rank | 0.23724 | 0.16316 | 0.11925 |
| delta_diagonal_greedy | 0.32747 | 0.30044 | 0.15671 |
| delta_greedy | 0.32466 | 0.27440 | 0.11079 |

`delta_single_rank` retains events with largest leave-one-out matrix changes. `delta_diagonal_greedy` repeats the greedy search using only diagonal changes. `delta_greedy` is the fixed primary candidate. Existing baseline selections remain unchanged.

## Primary development comparisons

At k=4, positive values mean delta_greedy reduced prediction error; intervals resample queries.

- Versus gradient_joint: reduction -0.16741, paired 95% interval [-0.30712, -0.06083], wins/ties/losses [5, 1, 14].

- Versus agop_full: reduction -0.15883, paired 95% interval [-0.29446, -0.05919], wins/ties/losses [2, 5, 13].

- Versus delta_diagonal_greedy: reduction 0.02604, paired 95% interval [-0.03911, 0.09557], wins/ties/losses [8, 7, 5].

| k=4 method | Probability error / percentage points | Decision agreement |
|---|---:|---:|
| random | 5.15113 | 96.72% |
| recent | 3.84775 | 95.00% |
| gradient_abs | 1.00765 | 100.00% |
| gradient_joint | 0.69788 | 100.00% |
| agop_diag | 0.74714 | 100.00% |
| agop_full | 0.53405 | 100.00% |
| agop_rank2 | 0.63015 | 100.00% |
| delta_single_rank | 0.81409 | 100.00% |
| delta_diagonal_greedy | 2.25189 | 95.00% |
| delta_greedy | 2.22016 | 95.00% |

## Cost and verification

Reused 5120 native predictions; selection added no native forwards. Estimated 890 matrices with 14240 expectation-gradient evaluations in 0.36 seconds.
Separately reloaded native TGAT and replayed 144 distinct per-query selected/boundary sets. Maximum replay difference: 0 logit. This is an implementation audit by the same agent.
Analytic checks cover aligned masked linear gradients, nonlinear chain-rule removal, irrelevant events, indefinite differences, and a fixed full-matrix greedy reference. Saved greedy traces are checked for minimal scores and exactly one removal per step.

## Interpretation boundary

A difference between two AGOP matrices measures a change in squared sensitivity geometry. It can be indefinite; it is not an AGOP, an event's intrinsic matrix, or a nonlinear interaction estimator. Matching matrices does not ensure matching outputs.
This test compresses 8 selected root events while retaining other history. The same complete native-output table estimates all matrices and supplies evaluation values: this is a transductive exact-estimator experiment, with no runtime or blind-test claim.
The original outputs were inspected before this idea was implemented. The new protocol was locked before its selection run; its bootstrap intervals are descriptive development evidence. No best candidate was substituted into the primary rule after outcomes.
The result does not trigger automatic tuning or fresh-target measurement. Candidate matrices, greedy proposals, event sets, native outputs, code/parent hashes and replay records are retained.
