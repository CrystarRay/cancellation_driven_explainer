# Signed AGOP historical input-feature explainer

The primary implementation assigns a signed logit contribution to each original input coordinate of one or two fixed historical Wikipedia edit events. It retains an explicit event ID and zero-based original column for every score. It uses the complete frozen TGN gradient at the midpoint between the fitting reference and the observed joint raw inputs. Every changed feature propagates through every native message recipient and temporal-attention lookup that uses that edit. Event identities, chronological retrieval, elapsed time, the GRU hidden operand before the affected native batch, and trained weights remain fixed. The output explains an internal intervention on an observed edit's encoded attributes. Individual column names or token changes cannot be recovered from these scores.

## Shared prior and inherited baseline

Each seed uses its own FEX1 uncentered second moment of 36 fitting gradients in original feature coordinates (172×172), reused from FEX2's raw geometry archive. Each underlying historical feature function included the edit's recurrent and direct temporal uses. Both query donors share that seed's coordinate convention. FEX4 applies the prior separately to their within-event allocations; the function differentiated at the joint midpoint includes nonlinear cross-event dependencies. The two event IDs remain distinct even when the same raw column is influential in both.

The inherited comparator projects each observed-point event gradient onto the previously registered FEX2 rank-16 basis, reconstructs it in original coordinates and multiplies by the signed difference from fitting mean. Rank 16 provides continuity with the earlier comparator; increasing it to the full space recovers the ordinary gradient × difference. Both methods still pay for one full query reverse pass. Its rank is independent of selecting k=4, 8, 16 or 32 feature cells. No new low-rank model was selected using FEX4 results.

## One new AGOP allocation rule

For each event let d be observed minus reference and h the corresponding block of the **joint** midpoint gradient. Use the four fixed whole-event observed/reference combinations to obtain each event's signed two-player cooperative-game credit b: average that event's measured full-feature change with the other event entirely observed and entirely at reference. A single event uses the observed-minus-reference logit. These measurements preserve event structure and precede all cellular ranking.

Normalize the fitting matrix M to trace 172, then add a predeclared numerical ridge of 10⁻⁶ I, yielding the positive definite C. Find a slope w minimizing (w−h)ᵀ C⁻¹ (w−h) subject to dᵀw=b. The solution is

**w = h + C d (b − dᵀh)/(dᵀ C d), A(e,j) = dⱼwⱼ.**

The correction is the least expensive displacement from h under this metric. If C were the covariance of an uncertain slope, this form would correspond to a mean conditioned on one noiseless linear observation. Here C is the uncentered predictive gradient second moment and is used as a metric. No stochastic posterior calibration is asserted. The correction favors directions that the frozen link predictor uses across the fitting queries. The full midpoint slope survives outside the learned predictive span. With identity C this formula exactly reduces to FEX3's isotropic V1 comparator. A zero displacement gives zero credit; unchanged coordinates have zero score. Raw-coordinate sorting uses absolute signed magnitude, breaking ties by event-major index. Full event totals are enforced by algebra; agreement with an individual discrete Owen contribution or high-fidelity finite group intervention must be measured independently.

## Development decision

The registered revision improved mean removal from 0.15069 (rank-16 inheritance) to 0.16173 and lowered mean retention error from 0.14915 to 0.12030. This passed promotion over inheritance, sealing the full-metric revision as the FEX4 primary AGOP candidate. The unchanged isotropic secant achieved 0.15973 and 0.12141. Its respective differences of +0.00200 removal and +0.00112 retention-error reduction fell below the 0.005 minimum registered for an AGOP-specific development gain. Midpoint alone achieved 0.16492 and 0.11856. The promotion test and the specificity test therefore had different outcomes before confirmation. No second method or hyperparameter sweep was attempted.

In the separately enumerated eight-player development games, all other cells were fixed to observed values. The full-metric correction had 0.000439 mean absolute error to exact feature Owen credit, versus 0.000426 for the isotropic correction, 0.000532 for midpoint, 0.000252 for IG16, and 0.000178 for four sampled Owen orders. Satisfying an event-level constraint cannot identify its 172 individual credits. [Registered hypothesis](agop/REVISION_PROTOCOL.md) · [Signed development measurements](agop/development.csv) · [Decision lock](agop/decision.json)

## Running the software

From this output directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/home/chenruizhang/.conda/envs/TemGX/bin/python
"$py" source/agop.py 126642 --seed 11 --level 2 --method agop_secant --k 8
```

Both agop_secant and agop16 accept native positive Wikipedia query IDs whose designated source and destination last messages lie in the preceding 200-event batch (distinct IDs for Level 2). For a fresh eligible query the CLI replays the chronological prefix, reconstructs the previous batch GRU outputs, and verifies the observed and full-reference logits against separate native replay. A measured FEX3 query may reuse its qualified cached context; --fresh forces replay. Its JSON gives 172 signed coordinates per real edit ID and selected raw cells with observed and reference values. The function score(oracle, x, ref, query, seed, method) also accepts a compatible native feature oracle and returns event-major scores directly.

The development CLI smoke test for target 126642, seed 11, used fresh replay. Its 344 cell scores agreed with the sealed compact-context results within 3.82e−16, with native/reference reconstruction error 2.67e−15 or smaller. In the first-ranked feature the algorithm assigned −0.06096 to edit 126568, column 61; that observed input value was −0.10530 and its reference was 1.43880. The public method returns this signed attribution without candidate-wise final-set feedback. [Example with all 344 coordinates](agop/example_q126642.json)

## Cost accounting

The full two-event method requires one reverse pass evaluated on one midpoint input, a four-row native forward batch, and two 172×172 matrix–vector products. The inherited projection uses one observed-point reverse pass and two small basis transforms. The fitting gradients were computed once per seed; the logged FEX1 collection of 36 gradients took 0.455–0.627 s after constructing their native contexts. Formation and eigendecomposition of all four prior geometry comparators took 0.007–0.010 s per seed. Historical construction of the target contexts requires chronological replay, whose archived FEX1 timing also includes development/test initialization and qualification (9.24–9.79 s per seed jointly). No standalone fit-prefix-only time was recorded. Using the prior for Q subsequent predictions amortizes those offline costs over Q; its online method still needs a query derivative and the associated native state. Distinguish these expenses when comparing with model-agnostic coalition baselines.
