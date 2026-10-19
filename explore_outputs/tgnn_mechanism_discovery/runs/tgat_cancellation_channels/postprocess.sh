#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_cancellation_channels
"$python_bin" -m sampling_cliff.cancellation_channels analyze > "$run_dir/analysis_output.json"
"$python_bin" "$run_dir/audit.py" > "$run_dir/audit_output.json"
"$python_bin" "$run_dir/plot.py"
"$python_bin" "$run_dir/write_report.py"
sacct -j 26358,26359,"$("$python_bin" -c 'import json;d=json.load(open("explore_outputs/tgnn_mechanism_discovery/runs/tgat_cancellation_channels/jobs.json"));print(",".join(str(x) for x in d["outcomes"].values()))')" --format=JobID,JobName,State,ExitCode,Elapsed,TotalCPU,MaxRSS -P > "$run_dir/job_accounting.txt"
