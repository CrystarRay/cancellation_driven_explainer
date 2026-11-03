# Execution and reproduction

This is an exploratory extension of `../agop_memory_geometry_v1`, not a fresh
test split. It imports that run's unmodified replay implementation and uses its
frozen initial memory, fitting/held-out gradients, checkpoint and data. All
parent manifest entries, source hashes and asset hashes were verified before
constructing new bases. The parent directory is not modified.

Interpreter: `/home/chenruizhang/.conda/envs/TemGX/bin/python`.
Run from the repository root with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`. CPU only, eval mode, no training.

Commands, in order (`python` means the interpreter above):

```bash
python -m unittest discover -s explore_outputs/agop_memory_temporal_v1 -p 'test_*.py' -v
python explore_outputs/agop_memory_temporal_v1/run.py prepare
python explore_outputs/agop_memory_temporal_v1/run.py analyze
python explore_outputs/agop_memory_temporal_v1/run.py response
python explore_outputs/agop_memory_temporal_v1/report.py
```

The two analytic unit tests check a rotating sensitive subspace and a
scale-only change that must not look like rotation. `prepare` receives fitting
gradients only and locks all ranks and random seeds before the new held-out
analysis. `response` independently rebuilds each perturbed trajectory and
asserts exact zero-perturbation prediction agreement and final checkpoint
restoration. Its stdout/stderr is saved in `response.log`.

`report` independently recomputes directional predictions and energy summaries
from raw forward arrays; checks basis orthogonality, complement membership,
input rounding, finite values and the partition of whole-graph memory energy;
and reports all finite-step disagreements without filtering cases.

In addition to held-gradient calibration, the report includes descriptive
energy calibration against each matching horizon's fitting AGOP (updates
1/2/4/8). This checks out-of-partner energy transfer; it is distinct from a
held-gradient linearity check. Neither provides the signed change of an
individual prediction using AGOP alone.

Main result averages node-level capture equally. The NRMSE diagnostic pools
actual squared response, so it is energy weighted; node-level NRMSE is also
saved. The actual-response table keeps every node, horizon and step size.
The random-complement capture averages 32 subspaces, while forward evaluation
uses all 8 directions of the first fixed subspace only.

NPZ and JSON outputs refuse overwrite. Reproduction should use a new sibling
directory with scripts and PLAN.md, keeping byte-identical parent assets.
`PROTOCOL.json` records script and plan hashes and `BASIS_LOCK.json` records
every fitted-basis hash. The final manifest records all delivered artifacts.
