#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_path_direction
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
"$python_bin" "$run_dir/describe_controls.py" > "$run_dir/controls_output.json"
"$python_bin" "$run_dir/audit.py"
"$python_bin" "$run_dir/plot.py"
sacct -j 26024 --format=JobID,State,Elapsed,TotalCPU,MaxRSS,ExitCode -P > "$run_dir/job_accounting.txt"
"$python_bin" "$run_dir/write_report.py"
