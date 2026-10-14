# Candidate phenomenon: historical equifinality

## Behavior

The current Wikipedia Batch-100 evidence suggests that restoring a TGAT's
scalar prediction is not the same as restoring how that prediction depends on
historical events.

After transplanting the displaced candidate's full lower subtree into the
admitted candidate, the 100 cases split as follows:

| Prediction moves toward outside state | Dependency profile moves toward outside state | Cases |
|---|---|---:|
| yes | yes | 67 |
| yes | no | 10 |
| no | yes | 21 |
| no | no | 2 |

The Spearman association between continuous output-distance reduction and
dependency-profile-distance reduction is only 0.166.  Among the 12 cases whose
dependency profile worsens, 10 nevertheless move the prediction closer to the
outside state.  Their median output-distance recovery is 36.3%, while median
dependency-profile recovery is -11.7%.

## Concrete interpretation

Suppose two histories both produce logit 0.6.  In one history, deleting event B
changes the logit to 0.5; in the other, deleting B changes it to 0.1.  The output
matches, but the model is relying on B very differently.  The observed TGAT
cases are the multi-event version of this example: a patch can restore the
answer while leaving a different deletion-response vector.

This is provisionally named **historical equifinality**:

> Different internal configurations of historical evidence can realize a
> similar prediction in the same frozen TGNN.

The measurement uses deterministic fixed-window deletion interventions, not a
stochastic explainer, so explainer search noise cannot account for the split.

## Mechanistic candidates

1. **Multiple restoration paths.** Candidate-subtree state and root-query state
   may compensate for one another.  The 100-case joint-path experiment tests
   this directly.
2. **Historical support shock.** Two cases (targets 137714 and 150707) worsen
   when edge+time is transplanted but improve sharply after also transplanting
   the valid-slot mask.  Their mask increments are +0.5145 and +0.2379.
3. **Content-lag compatibility.** Time-only patching is null in aggregate, yet
   adding time to edge content improves the reduction in 70/100 cases.  This
   motivates matched content-lag permutation tests rather than interpreting
   time as an independent evidence channel.

## Current status

This is a post-hoc mechanism candidate, not yet a confirmed general law.  Its
strongest next tests are already preregistered and running:

- a frozen 100-case joint candidate+time+root-query intervention;
- a controlled equal-count Edge x Time factorial and content-lag permutation;
- a separately frozen Reddit Batch-100 replication.

The hypothesis should be weakened or rejected if the joint paths do not
systematically explain the quadrant split and the output/profile decoupling
does not reproduce on Reddit.
