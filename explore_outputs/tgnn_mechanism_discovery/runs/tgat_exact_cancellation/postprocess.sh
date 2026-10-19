#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_exact_cancellation
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
"$python_bin" -m sampling_cliff.exact_cancellation analyze > "$run_dir/analysis_output.json"
"$python_bin" "$run_dir/audit.py"
"$python_bin" -m sampling_cliff.cancellation_prediction analyze > "$run_dir/analysis_fresh_output.json"
"$python_bin" "$run_dir/audit_fresh.py"
"$python_bin" "$run_dir/validate_positive_cases.py" > "$run_dir/positive_validation_output.json"
"$python_bin" "$run_dir/plot.py"
sacct -j 26354,26355,26356,26357 --format=JobID,State,Elapsed,TotalCPU,MaxRSS,ExitCode -P > "$run_dir/job_accounting.txt"
"$python_bin" "$run_dir/write_report.py"
