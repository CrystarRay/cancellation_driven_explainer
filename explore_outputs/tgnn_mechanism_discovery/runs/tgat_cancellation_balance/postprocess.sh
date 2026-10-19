#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_cancellation_balance
"$python_bin" -m sampling_cliff.cancellation_balance analyze > "$run_dir/analysis_output.json"
"$python_bin" "$run_dir/audit.py" > "$run_dir/audit_output.json"
"$python_bin" "$run_dir/plot.py"
"$python_bin" "$run_dir/write_report.py"
job_ids=$("$python_bin" -c 'import json;from pathlib import Path;p=Path("explore_outputs/tgnn_mechanism_discovery/runs/tgat_cancellation_balance/jobs.json");print(",".join(map(str,json.loads(p.read_text()).values())))')
sacct -j "$job_ids" --format=JobID,JobName,State,ExitCode,Elapsed,TotalCPU,MaxRSS -P > "$run_dir/job_accounting.txt"
"$python_bin" "$run_dir/final_checks.py"
