#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_cancellation_geometry
"$python_bin" "$run_dir/analyze.py" > "$run_dir/analysis_output.json"
"$python_bin" "$run_dir/audit.py" > "$run_dir/audit_output.json"
"$python_bin" "$run_dir/audit_coefficients.py" > "$run_dir/coefficient_audit_output.json"
"$python_bin" "$run_dir/plot.py"
"$python_bin" "$run_dir/write_report.py"
sacct -j 26368,26369,26370,26371 --format=JobID,JobName,State,ExitCode,Elapsed,TotalCPU,MaxRSS -P > "$run_dir/job_accounting.txt"
