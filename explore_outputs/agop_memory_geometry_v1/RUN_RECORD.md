# Execution and reproduction record

Worktree: `/home/chenruizhang/.paseo/worktrees/1i2uat4y/old-camel`.
Python: `/home/chenruizhang/.conda/envs/TemGX/bin/python`.
Each command uses `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONDONTWRITEBYTECODE=1`. CPU only, frozen checkpoint, no optimizer or training.
Paths and SHA256 identities for all four assets are in `selection.json`.

Executed stages use the following commands, each with stdout/stderr saved to
the corresponding log in this directory:

```bash
python explore_outputs/agop_memory_geometry_v1/core.py prepare
python explore_outputs/agop_memory_geometry_v1/core.py prefix
python -m unittest discover -s explore_outputs/agop_memory_geometry_v1 -p 'test_*.py' -v
python explore_outputs/agop_memory_geometry_v1/smoke.py
python explore_outputs/agop_memory_geometry_v1/qualify.py
python explore_outputs/agop_memory_geometry_v1/geometry.py fit
python explore_outputs/agop_memory_geometry_v1/geometry.py test
python explore_outputs/agop_memory_geometry_v1/geometry.py analyze
python explore_outputs/agop_memory_geometry_v1/geometry.py response
python explore_outputs/agop_memory_geometry_v1/report.py
python explore_outputs/agop_memory_geometry_v1/audit.py
python explore_outputs/agop_memory_geometry_v1/write_report.py
python explore_outputs/agop_memory_geometry_v1/report.py --figures-only
```

`python` in this listing means the explicit environment interpreter above.
Fit runs only after numerical qualification passes. Test runs only after every
fit cache has been saved and hashed in FIT_LOCK.json; it checks source and cache
hashes before reading held-out gradients. State restoration is asserted after
each case. Most structured outputs use exclusive creation and refuse overwrite.

The first fit invocation failed while serializing a NumPy boolean. Its files
and original source are preserved in failed_serialization_attempt/. The second
fit invocation restarts all cases after the documented bool conversion. The
final audit checks every array in the first node against that preserved attempt.

Source locks contain absolute paths because native TGN code and checkpoint
assets live outside this repository. To reproduce on another machine, resolve
those paths to byte-identical files first. Use a fresh isolated sibling output
directory containing the scripts and frozen protocol files, rather than
overwriting this evidence. Recreate source locks for that location. The
historical serialization-equality check additionally requires the preserved
failed attempt; it is an audit of this run, not a scientific endpoint.

Visual review corrected the heatmap colorbar placement and synchronized node
colors across temporal panels. The figures-only rendering command verifies
that every aggregate metric equals the saved RESULTS.json before redrawing;
it does not overwrite metric files.

PLAN.md is retained as the original proposed protocol, including its historical
"not executed" status. NUMERICAL_PROTOCOL.json freezes details selected from the
excluded smoke. SOURCE_AMENDMENT.md and SOURCE_LOCK_v2.json supersede the original
source lock for execution. REPORT.md and RESULTS.json describe the completed
run; FINAL_AUDIT.json and MANIFEST.json record validation and artifact identities.
