# Independent numerical validation

The complete structural population, native group-intervention oracle and held-out statistical comparisons passed independent checks. The sparse-workload validation and the extreme-history stress test address different populations.

## Structural enrollment

An independent forward sweep assigned every node an arbitrary-length integer bitset containing its ancestral raw-feature event IDs. Each committed native last-message update took the union of the two pre-commit node sets and the selected event ID. Direct slots were independently retrieved at the strictly preceding timestamp of each recursive attention query. At each target, union over all native readout-memory sites and explicit historical slots produced the complete event set. Its size and every individual donor identity agreed with the backward census for all ten queries. The check also reproduced direct-only, recurrent-only and mixed membership for each event. The 311,446 reachable query/event cells correspond to **53,568,712** structural query/event/coordinate cells. These are opportunities to measure effects, not a count of influential features. [Independent counts and population hashes](audit/populations_reproduced.csv)

A separate forward propagation computed exact integer path multiplicities and minimum/maximum depth for all 24 selected donors. The results agreed with the backward census in all cases. The enrollment audit verified 24 exclusion manifests, the four new query IDs and endpoint pairs, all 24 distinct donor IDs, all 18 panel definitions, event-major coordinate addressing, group sizes and within-panel uniqueness. The two development queries were deliberately reused H0 targets. All queries share one Wikipedia event stream. [Donor path checks](audit/donor_depth_reproduced.csv) · [Enrollment checks](audit/enrollment_reproduced.csv)

## Original computation and gradient

The audit loaded the three checkpoint files by SHA-256, verified the repaired-mask full-float64 architecture and frozen parameter hashes, and explicitly edited their original shared raw-feature table. Each independent forward replay preserved the original native 200-event groups, pre-commit snapshots, last-message selection, chronological eligibility and native attention/decoder. Outside the donor-to-query interval an unchanged pre-donor prefix was reusable. Inside it the full network state was recomputed, including rows outside the compact oracle's graph. At the joint midpoint the original stateful raw-message and last-message updater were called for **every** committed batch. Other probes used the separately inherited vectorized full-graph equivalent. After each edit the factual features were restored. Checkpoint parameters and shared table values were verified after the final probe.

The four-donor checks included the structurally selected direct, medium, long and deep-tail donors together in each case. Five variants covered factual, all rows at fitting reference, joint midpoint and ±1e−5 times a deterministic unit direction. Stored measurements include elapsed time for each full replay variant.

| Split | Seed | Max full-state vs compact logit discrepancy | Centered directional gradient error |
|---|---:|---:|---:|
| Dev q135863 | 11 | 1.78e−15 | 1.61e−10 |
| Test q142071 | 11 | 1.78e−15 | 7.42e−11 |
| Test q142071 | 29 | 8.88e−16 | 1.14e−11 |
| Test q142071 | 47 | 4.44e−16 | 2.69e−11 |

The predeclared tolerances were 1e−8 logits and 2e−5 absolute derivative discrepancy. The gradient check establishes absolute accuracy on sampled directions and cannot resolve tiny individual derivatives in saturated memory paths. Serial versus batched exact interventions across all 3,672 held-out registered group observations agreed within 9.77e−15 logits. An additional 546 per-game distinct nominated groups across the 36 games were evaluated afresh after score lock and matched the saved values. [Development native check](audit/panel_dev_11.csv) · [Held-out seed 11](audit/panel_test_11.csv) · [Seed 29](audit/panel_test_29.csv) · [Seed 47](audit/panel_test_47.csv)

## Effects in expensive full-history cones

A supplementary full-graph stress test used the earliest and maximum-minimum-depth donor of the first development and confirmation queries. It simultaneously replaced all 172 raw coordinates in one donor, then the other, and then both. Every configuration was replayed from reset through the native query boundary. At q142071 the earliest donor e22 had paths of 6–428 updates; e4422 had paths of 74–304 updates. The measurements preserve the cost of complete history propagation even when the final effect is small.

| q142071 checkpoint | Δ(e22) | Δ(e4422) | Δ(both) | Signed I |
|---|---:|---:|---:|---:|
| 11 | −0.00088088 | +0.00003901 | −0.00084192 | +4.63e−8 |
| 29 | +0.00089121 | +0.00005860 | +0.00093467 | +1.51e−5 |
| 47 | −0.00102564 | −0.00003999 | −0.00106559 | −4.25e−8 |

The two extreme donor rows each had a measurable effect under every checkpoint. None of these three reference-dependent interactions qualified as material under the registered absolute and relative rule. A single extreme-history complete forward here took **1.98–2.63 s** (median 2.25 s) under concurrent CPU load; the setup cost is also recorded per process. In the development stress q135863 the same donors had depths 20–392 and 77–268. Effects were again measurable on each seed. This test establishes that very old, high-cost events can reach prediction functionally. It covers two structurally chosen events and a whole-row intervention, far from a random sample of all high-cost groups. [Held-out seed 11 extreme replays](audit/extreme_test_11.csv) · [Seed 29](audit/extreme_test_29.csv) · [Seed 47](audit/extreme_test_47.csv)

## Coalition credit and quadrature

A supplementary six-coordinate game used the first three changing addresses of each event in the first direct/deep-tail panel per split. The 64 native coalition logits allowed exact flat Shapley credits using all 720 feature orders and exact grouped Owen credits using all 72 contiguous-event orders. The same solver implementation and sample caps as the primary benchmark ran against this complete game. Estimated credits matched their exact targets to at worst 3.21e−11 logits across the three test seeds. Summing the *exact* credits to estimate observed-background group effects produced 4.13–5.10% relative L1 error across all 63 nonempty groups. This diagnostic isolates the difference in attribution targets from sampling errors. A tiny credit-sum residual does not guarantee accurate estimation for arbitrary subsets. Six coordinates also cannot establish convergence for larger coalition games. [Restricted games and exact credits](audit/coalition_test_11.npz) · [Seed 29](audit/coalition_test_29.csv) · [Seed 47](audit/coalition_test_47.csv)

The 16-point IG budget passed sum completeness for all six primary development panels but failed the held-out tolerance in **2 of 36**. All failed scores remain in the benchmark. A check of the sum addresses the full-panel contrast; groupwise accuracy has to be assessed separately. [Held-out residuals](tables/test_games.csv)

## Independent metric and leakage audit

From the saved native logits, component scores and selection seals the audit reconstructed all group effects, group estimates, physically changed feature addresses, register membership, and the count of native requests. Of 3,672 held-out group/model observations, 399 coincided with native feature masks used by at least one calibration method in the same panel. **3,273 remained unseen.** Each was also checked against every calibration call in all panels for the same target and model, using the changing (event, feature-column) addresses. There were zero extra exclusions from that stricter check. Some prescribed single-event subsets can occur in multiple panels, and several methods can nominate the same group. These are clustered measurements. [Effective-address overlap](audit/test_mask_overlap.csv)

Mean absolute error, relative L1 error, Spearman ranking and their 5,000-replicate query-cluster intervals were independently reproduced for all seven estimators. The relative-error denominator floor is 1e−6 times the number of observations within the query and seed. The summed-singleton normalized error was **0.05518 [0.04609, 0.06193]**, while the observed-gradient estimate was **0.13054 [0.10549, 0.15169]**. Endpoints and checkpoints remain grouped within each of the four confirmation targets in resampling. The independent computation also reproduced paired differences between methods, pairwise interaction error, and material-pair sign agreement from the original effects. Only 22 of 1,080 unseen deep/deep groups exceeded 1e−6 logits. This panel contributed 0.000139 out of 5.57444 total absolute logit units across unseen requests, or roughly 0.0025%. Overall accuracy therefore gives little direct evidence about materially influential deep/deep groups. As a numerical sensitivity check, using a different floating-point reduction order for the same credits gave up to 1.44e−7 difference in mean Spearman correlation by breaking near ties. Using the sealed score vectors reproduced the reported rank intervals. This discrepancy had no bearing on the method gate. [Independently reproduced statistics](audit/test_cluster_metrics.csv)

## Reproduction

Use the frozen model assets and the TemGX environment. Run the following commands from this experiment directory after the corresponding release and score barriers. These scripts do not modify the original checkpoints.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python source/validate_population.py
python source/verify_enrollment.py
python source/validate_native.py dev 11 panel
python source/validate_coalitions.py dev 11
for seed in 11 29 47; do
    python source/validate_native.py dev "$seed" extreme
    python source/validate_native.py test "$seed" panel
    python source/validate_native.py test "$seed" extreme
    python source/validate_coalitions.py test "$seed"
done
python source/verify_joint_metrics.py dev
python source/verify_joint_metrics.py test
```
