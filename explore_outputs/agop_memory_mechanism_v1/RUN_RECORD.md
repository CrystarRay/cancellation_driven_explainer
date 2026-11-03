# Execution and reproduction

Exploratory extension of `agop_memory_geometry_v1` and
`agop_memory_temporal_v1`. Both parent directories are unchanged. The original
native-valued replay and fixed checkpoint/data are imported without changes.
No training, event deletion, new gradient collection, or model-weight changes.

Interpreter: `/home/chenruizhang/.conda/envs/TemGX/bin/python`.
Environment: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONDONTWRITEBYTECODE=1`. Run from repository root. CPU only.

Commands (`python` means the interpreter above):

```bash
python -m unittest discover -s explore_outputs/agop_memory_mechanism_v1 -p 'test_*.py' -v
python explore_outputs/agop_memory_mechanism_v1/run.py prepare
python explore_outputs/agop_memory_mechanism_v1/run.py fit
python explore_outputs/agop_memory_mechanism_v1/run.py intervene
python explore_outputs/agop_memory_mechanism_v1/report.py
```

`prepare` validates parent manifests, source identities, assets, cases and
all candidate reading boundaries, then freezes the protocol/script/plan hash.
Reading boundaries at tied timestamps are excluded structurally; no artificial
timestamp offset is introduced.

`fit` reads 8 fitting partners only. It scans every valid native boundary
between the anchor's first and sixteenth updates, using all eight frozen late
residual directions and both signs at the primary step. It stores the complete
response arrays, then locks all five maximum-increase intervals before any new
held-out state patch is evaluated.

`intervene` uses 16 fixed held-out partners disjoint from the previous
forward-response subset. Their gradients had been observed in the original
geometry experiment; this is not an untouched test cohort. The script evaluates
all eight combinations of anchor perturbation state, other-node perturbation
state, and reading context. Every direction, sign, and both amplitudes are kept.

For exact reconstruction, finite perturbation differences are computed from
native float32 states in float64, added to the requested baseline in float64,
and converted back to float32. The natural endpoints are asserted bitwise equal
to independently replayed perturbed states. Pure zero patches and repeated
fitting endpoint predictions are also checked. The readout uses its native
forward implementation with fixed weights throughout.

`report` independently checks the selected intervals from raw fitting arrays,
uses all six factor-addition permutations to audit the subset-weight Shapley
calculation, checks additivity, and reports both amplitudes without outcome
filtering. Contribution signs are retained. The figure normalizes by the
absolute total energy change, so negative factors remain negative.

Stage stdout/stderr is saved in `prepare.log`, `fit.log`, `intervene.log`, and
`report.log`. Outputs use exclusive creation and refuse overwriting completed
evidence. Reproduction should use a fresh sibling directory with scripts and
PLAN.md and byte-identical parent dependencies. The final manifest records the
delivered artifacts and confirms both parents were unchanged.
