# Conditional stage 2, frozen before stage 1 comparison results

Run only if stage 1 development fails the mean-beats-all-four goal.
Same cases/checkpoints/metric/caps. No use of any baseline's chosen sets/scores.
Initial unchanged mechanism combination (50k surrogate sets); keep native empty
and singleton query cache. Evaluate the old winner and surrogate top64 sets
with the native model, then iterate: top4 native-scored states generate all
one-event additions/removals/swaps and two-event additions within the cap.
Evaluate the 16 highest mechanism-scored unqueried candidates. If none remain,
fall back to unqueried visited mechanism proposals. Stop at 500 total unique
native full-logit queries INCLUDING empty and singletons, or exhausted choices.
Allow 60k unique surrogate sets total, including the initial 50k. Return the
lowest native-logit evaluated set, allowing empty deletion. This ensures no
worse true fidelity than its own uncorrected winner (up to numerical precision),
not superiority over external baselines. Native joint queries ARE used in
selection and counted; additional lower/top-layer computations also recorded.
QIEA remains native500 iterations, not asserted identical wall time or FLOPs.
One candidate only; do not increase limits or tune on confirmation outcomes.
