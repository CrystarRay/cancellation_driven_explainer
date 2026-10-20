# Verifier brief (given verbatim to every independent verifier subagent)

You did not write this code. Verify the stated claim against the run directory. Return exactly one
verdict: PASS, FAIL, or CONCERNS, followed by evidence (file paths, numbers, commands you ran).
Do not modify repository files; write any scratch output under a new temp directory.

Required checks:
1. Recompute fidelity from the saved explanation sets (`runs/**/shard*.jsonl`, field `kept`) with a
   freshly loaded model in a NEW process (use `benchmark/bench/host.py:load_model`, no cache), using
   the frozen plans (`benchmark/plans/*.json`), and compare with `replay/*.jsonl` (tolerance 1e-6).
2. Targets, candidate sets, caps and explanation types match across all methods for each cell
   (same case_ids; explanation sizes within floor(phi*N) for protocol-compliant variants; note any
   round-cap native variants). Plans' digests equal `benchmark/plans_lock.json`.
3. Held-out integrity: held-out case ids were locked (git history of plans_lock.json predates the run);
   no tuning used held-out cases; no baseline outputs were used as proposals by our method
   (read `benchmark/bench/ours.py`).
4. Compute accounting: `full_forward_calls` <= 500 for our method (count includes f(Gc)); partial and
   surrogate computations reported separately; wall-clock per case vs QIEA-TGX+.
5. Ablation: `cgs_additive` runs the identical search code path and budget with only the scorer
   replaced (additive net single-event effects); confirm by reading the code.
6. Recompute paired query-bootstrap 95% CIs (10,000 resamples) and W/T/L for ours vs best baseline and
   vs ablation per cell.
7. Read the code for leakage and protocol bugs (e.g. surrogate secretly exact, evaluations not counted,
   budget exceeded, sets outside candidates, factual/counterfactual sign errors).
