#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_gate_clock
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
"$python_bin" "$run_dir/analyze.py" > "$run_dir/analysis_output.txt"
"$python_bin" "$run_dir/audit.py"
"$python_bin" "$run_dir/plot.py"
sacct -j 26350,26351,26352,26353 --format=JobID,State,Elapsed,TotalCPU,MaxRSS,ExitCode -P > "$run_dir/job_accounting.txt"
"$python_bin" "$run_dir/write_report.py"
