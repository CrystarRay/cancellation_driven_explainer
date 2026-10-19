# TGAT Why: split the historical-state and candidate-token paths

Date: 2026-10-14. Scope: TGAT only, Wikipedia and Reddit, existing 100-case
manifests/checkpoints. This is a targeted mechanistic follow-up on previously
examined cases, not an untouched confirmatory sample or novelty proof.

## Motivation and already-observed information

Existing joint restoration is strong, but a patch named `root_query` actually
changes the root's lower historical state at three places in the frozen code:
the projected attention query, the residual entering attention LayerNorm, and
the separate root-state input of the post-attention merger. It does not isolate
query/key compatibility. The candidate token similarly affects both K and V.

An initial arithmetic inspection of existing 2x2 raw profiles has already taken
place. Its median raw interaction L1 is about 0.1669/0.3366 for Wikipedia/Reddit;
its median projection on the natural profile change is about +0.0067/-0.0218.
This is post-hoc analysis, and cannot be described as prospectively registered.
Neither nonzero L1 nor stronger joint NL1 restoration proves dominant synergy.

## New path intervention, frozen before its outcomes

Use the current `run_with_root_attention` and deterministic fixed-window,
non-boundary deletion panels from the same joint-path artifacts. Hold all other
recipient computations fixed. P- displaced-slot state is the donor; P+ candidate
slot is the recipient. Capture the donor again under every matching mask.

Measure these 9 diagnostic variants:

1. Candidate K projection only.
2. Candidate V projection only.
3. Candidate K + V projections.
4. Projected Q only: change input of `w_qs`, keeping the unprojected Q residual.
5. Attention residual only: donor unprojected Q at `LayerNorm(fc(A V) + Q)`.
6. Root input to the final merger only.
7. Both root bypasses: attention residual + merger input.
8. All three root paths.
9. Candidate K/V + all three root paths.

Include the original content+time, root-state, and joint patches as 3 fresh
reconstruction controls. Require exact semantic correspondences:

- K+V versus original candidate content+time;
- all three root paths versus original `root_query`;
- all five paths versus original joint patch.

Check every baseline and per-event deleted logit/effect, with absolute bound
1e-6 for fresh-run reconstructions. No tolerance amendment based on behavioral
outcomes. Extended self-patch must be inert and every path hook must apply once
to the selected top root, with the original two-call contract preserved. Native
recorder identity uses the existing 1e-7 bound. If an integrity gate fails,
repair implementation and rerun identical cases; never replace cases.
Original natural profiles must reproduce saved joint-path effects within 1e-5;
this cross-run bound is separate from the fresh-run 1e-6 reconstruction bound.

## Readouts and execution

Report outside-reference NL1 distance reduction and positive count for every
path; raw profile-L1 distance reduction and event-wise signed response changes
are companion quantities. These are restoration diagnostics, not additive causal
percentages or proof of natural necessity. Raw signed projection decomposition
may be negative or exceed one and is reference-dependent.

Also derive the exact factorial decomposition from the already saved 4 profiles:
E11=natural inside; E01=root-state restored; E10=candidate restored;
E00=both restored; Eout=natural outside.
Candidate C=E01-E00; root S=E10-E00; interaction I=E11-E10-E01+E00;
residual R=E00-Eout. Verify E11-Eout=C+S+I+R, coordinate by coordinate.
Do not add medians of distances or of signed projection terms.

Keep all cases and zero/negative recoveries. First run 3 frozen hash ranks per
dataset as engineering smoke, then all 100 per dataset. Smokes overlap full runs.
No behavior-based stopping, threshold tuning, training, architecture comparison
or memory-interference endpoints. Budget: one CPU job, 2 hours total. Save code,
input and configuration hashes, source archive, run command and environment.

The predeclared discriminating question is whether restoration is carried mainly
by candidate K, candidate V, projected Q, or root-state bypasses in these hybrids.
This separates competing sufficient paths. Establishing a unique/minimal natural
mechanism, fresh-case prediction, and the temporal-specific part remains open.
