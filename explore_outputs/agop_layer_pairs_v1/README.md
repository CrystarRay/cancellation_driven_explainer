# Actual model-layer AGOP experiment

Start with REPORT_ZH.md and STAGE1_REPORT_ZH.md. The frozen protocol explicitly
separates internal representation geometry from subsequent event selection.

Use `/home/chenruizhang/.conda/envs/TemGX/bin/python` with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` from the repository
root. Run these in order, preserving completed outputs before any change:

```
run.py prepare
run.py geometry
analyze.py stage1
run.py select_events
run.py evaluate --split dev
run.py report --split dev
run.py evaluate --split validation
run.py report --split validation
analyze.py final
```

Script paths are relative to this directory. Native assets and their exact
paths/hashes are in SOURCE_LOCK.json. No native model file is modified.

Each `geometry/CASE.npz` contains `INPUT--OUTPUT__J`, shape
`[5 contexts, output_dimension, input_dimension]`, plus `__Y` and `__U`.
The full metric is exactly `mean(J.transpose(0,2,1) @ J, axis=0)`. Matrix-vector
products can be computed from these factors without materializing the matrix.
Pre-encoder uses the exact1720D orthonormal sum-coordinate representation of
the11008D input; features.py provides compression, expansion and lifting.
Its physical full metric is `Q @ M_compact @ Q.T`, where Q is the isometric
lift encoded by lift_direction. All other input coordinates are uncompressed.

Partial input cuts vary final endpoint messages, endpoint pre-update memory,
or candidate-support query memories while side paths stay fixed. Their
geometry evaluates conditional internal interventions. Event selection then
adds independently evaluated side-path changes, with a no-correction ablation.
This is not full-history backpropagation and not event-gate differentiation.
