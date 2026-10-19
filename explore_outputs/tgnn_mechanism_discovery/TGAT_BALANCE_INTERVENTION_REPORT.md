# Can endpoint balance be changed with matched real-event sampler overrides?

2026-10-15. **未通过配对覆盖门槛，未运行效应检验。** Candidate-only, non-training, existing Wikipedia/Reddit100+100 queries.

The bounded real-event sampler-override design fails the prespecified matching coverage requirement. No new full-query deletion/path-effect outcome was computed on either dataset. This is a feasibility result, not evidence that balance has no causal effect.

## Frozen feasibility result

| Dataset | Queries with structural treatment AND control | Queries matched on all five quantities | Median best discrepancy among profiled candidates | Coverage gate |
|---|---:|---:|---:|---|
| Wikipedia | 34/100 | 11/100 | 3.15% | Fail |
| Reddit | 14/100 | 5/100 | 2.89% | Fail |

Coverage required>=30 matched queries per dataset, BOTH datasets, before ANY new
masked-query or route outcomes, including smoke. Five simultaneous2% relative
calipers: focal local-history deletion-change norm, complement pooled-change norm,
root-state perturbation norm, projected Key token replacement norm and projected
Value token replacement norm. The median discrepancy uses only queries whose
bounded treatment/control pools could be profiled, not all100 queries.
The best discrepancy is taken among candidates actually profiled up to the
first-matched-event stopping rule, not an exhaustive optimum over unprofiled events.

Reddit has only14/100 queries with the requisite structural treatment/control
under this locked20-event pool and two-swap design. Relaxing the2% calipers alone
therefore cannot reach the required30/100 coverage in this cohort/design.

This searches the next20 real visible events outside each endpoint's old window,
two root swaps (one per endpoint), first32 structurally ranked treatment and32
control pairs per eligible event. One selected B/T/C triplet per query, first
numeric eligible B with a match; best caliper discrepancy and fixed ID tie-breaks.
All original100 queries per dataset remain in coverage; unmatched cases are not
replaced. Calipers, pool size and ranking were fixed before feasibility data.

## What was controlled

Same target query, historical event B, semantic focal p, TGAT weights, outside
clock, total physical reuse count, root-window size and direct top membership of B.
Treatment crosses balance .5 with an absolute change>=.25. Control makes the same
number of swaps while preserving BOTH endpoint reuse counts. All five quantities
above are matched T versus C. Old-context path count/frequency and focal selection
are inherited from the prior experiment. No outcome/gradient sign/readout term or
prior cancellation label enters pair selection.

All root members are observed, visible incident events and lower computation is
native, but top membership is FORCED and may differ from recent-K's output. This
is an intervention on the sampler. It is not proof of an equivalent naturally
occurring history edit. Full message directions, content and lag values are not
identical; magnitude matching alone would not uniquely identify balance's causal
effect even if coverage and the effect test passed.

## What this result means

The previous balance property remains a positive new-query predictive candidate
with its original complete prediction gate failed (Reddit raw AUC.6403<.65).
This feasibility test does not reverse that result or add causal support. The
present bounded design's overlap of structural candidates AND comparable
perturbation magnitudes is insufficient if the coverage gate fails. It does not
establish universal impossibility, absence of a causal balance effect, or failure
of the previously demonstrated path-cancellation mechanism.

Synthetic redistribution of deletion deltas would change which activation routes
carry a perturbation without changing actual B-membership. We did not substitute
that different intervention to rescue this structural-property test. A separately
scoped future activation study would need its own meaning and controls.

## Integrity and execution

- 89/89 regression checks pass, including no full-query outcomes in preparation,
 semantic focal/B protection, strict calipers, visible memberships, endpoint-local
 descriptor assembly versus native joint sampling, and conditional measurement
 reconstruction on a manufactured fixture (not a dataset outcome).
- Both full100-query preparation jobs completed. Model weights and vendor code
 unchanged; zero GPU or TGAT training; actual CPU/RAM accounting retained.
- Global immutable lock records both coverage gates and selected pairs. Source,
 protocol, input and asset hashes plus actual source archives are preserved.
- Independent audit reconstructs ALL structural rankings/counts and matching
 arithmetic; natively checks each query's selected pair or the closest pair for
 its first profiled event when unmatched. Other candidates receive arithmetic
 checks rather than exhaustive native replay. Selected joint-descriptor numerical
 checks use1e-5; original network unmasked/full/clamp bounds remain1e-6/1e-5.
- This is an internal audit on examined cohorts and existing checkpoints, not
 a third-party or new-cohort replication. No temporal-specificity/novelty claim.

## Artifacts

- [Frozen protocol](PREREG_TGAT_BALANCE_INTERVENTION.md)
- [Analysis](results/tgat_balance_intervention_analysis.json), [independent audit](results/tgat_balance_intervention_audit.json)
- [Global decision/selection lock](results/tgat_balance_intervention_lock.json)
- [Coverage figure PNG](TGAT_BALANCE_INTERVENTION.png) / [PDF](TGAT_BALANCE_INTERVENTION.pdf)
- [Commands](runs/tgat_balance_intervention/command.sh), [audit source](runs/tgat_balance_intervention/audit.py), [run summary](runs/tgat_balance_intervention/run_summary.json)
- Per-dataset results/*_balance_intervention_plans.json and source archives preserve
 all query coverage, candidate descriptors, selected pairs and failure records.

Implementation: [balance_intervention.py](../../src/sampling_cliff/balance_intervention.py).
