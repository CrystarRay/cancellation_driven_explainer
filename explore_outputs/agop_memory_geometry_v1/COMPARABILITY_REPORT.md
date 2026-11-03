# Comparison boundaries

All five methods share the same native memory coordinates, checkpoint, input
state, event trajectory, fitting partners, held-out partners and subspace rank.
The primary statistic is held-out gradient-energy coverage at rank8, computed
per node and then averaged equally across the five nodes. It is not accuracy,
an event-removal rank correlation, or an estimate across independently trained
models. Methods are:

| Method | Information used |
|---|---|
| Full AGOP | Full outer-product average of 256 fitting query gradients |
| Diagonal AGOP | Top diagonal entries of the same matrix; coordinate axes |
| Mean + random | Normalized signed mean fitting gradient plus random orthogonal complement;32 seeds |
| Memory PCA | Centered states of512 same-role nodes at the initial time |
| Random | Random orthonormal subspace;32 seeds |

Random and mean-complement controls average32 seeds for coverage. Finite-forward
response checks sample two directions per method; those two controls use the
first two fixed subspace seeds. Those response estimates therefore have less
Monte Carlo coverage than the main capture table. Both perturbation sizes and
the16 held-out partner indices were fixed before main geometry. The response
subset has8 historical neighbors and8 historical nonneighbors; full gradient
coverage uses all64 held-out partners per horizon.

The signed mean-gradient direction is not the mean-absolute-gradient event
ranking score used in the previous gate experiments. Here the baseline must
define a memory subspace, and its construction is frozen in PLAN.md.

All 256 fitting gradients and320 held-out gradients per node originate from
the same initial node memory. The other nodes' initial states are held fixed,
but subsequent updates and propagation through the whole graph remain active.
Sampling variation by partner is not independence by model or time origin.
Bootstrap intervals over five nodes are descriptive only. Temporal projector
drift is compared with within-horizon partner-bootstrap variation; neither is
a proof of global observability or a complete forgetting mechanism.

Full AGOP is theoretically optimized for fitting gradient energy at fixed rank;
only held-out capture and independent finite-forward responses are evidential
for generalization/calibration. A concentrated fitting spectrum alone is not a
discovery. Rank256-sample bounds, repeated partners and horizons, mean-direction
degeneracy and absolute sensitivity must be considered.

The native finite-float32 masked-attention issue also occurs in memory
coordinates. All geometry uses the qualified FullMaskGradient v2 convention,
with exact native-valued forwards. This boundary must accompany numerical
results: they are not unqualified vanilla-autograd TGN results. Finite changes
can still cross rounding bins or nonlinear boundaries, especially at1% input.

These nodes satisfy high historical-degree and activity requirements (14
eligible nodes). They do not represent inactive nodes or all graph states.
Queries are type-valid candidate links; half are historical neighbors, half
historical nonneighbors. No labels or classification performance are inferred.

The earlier event-gate experiments used different input coordinates, averaging
distributions and metrics. Their mean-absolute-gradient cancellation findings
and full-matrix deletion results cannot be transferred numerically to this
memory experiment. Any future Reddit/time-origin/checkpoint validation or
memory-compression intervention is a new study.
