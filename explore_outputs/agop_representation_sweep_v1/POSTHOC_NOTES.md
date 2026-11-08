# Reporting and posthoc diagnostics

The twelve representations, two diagonal ablations, case split, fitting masks,
scores and selection rules were frozen before native execution. The dev winner
was probability and was sealed before validation fitting. No method was added,
retuned, refitted or rerun after validation outcomes.

After the validation table, we inspected conditional event effects using the
already enumerated outputs. Specifically, for every validation target-event
pair we compared all two-event backgrounds with and without that event. A
sign flip requires effects below -1e-6 and above +1e-6. We selected the example
with largest minimum absolute effect on its two sides, solely for illustration.
This diagnostic was not preregistered; it does not estimate method improvement.

The example source rows, timestamps, bitmasks, before/after probabilities and
layer changes are saved verbatim. NetworkX exports a MultiDiGraph because
repeated interactions between the same endpoints are distinct temporal events.
Its source-to-destination arrow is a dataset convention; native memory and
neighbor propagation use both endpoints. The query row is marked is_query and
is not included in replay. History curves keep the native original 100-event
batch membership and last-message aggregation, not a different eventwise model.

Other descriptive diagnostics (head nullspace, orthogonal invariance and real
event-pair nonadditivity) were named in PROTOCOL.md. No chosen illustrative case
is used as confirmation of a universal mechanism or a generalization claim.

Plots were revised for label placement only. run.py and all selection locks
remain unchanged. Source and final artifact hashes are independently recorded.
