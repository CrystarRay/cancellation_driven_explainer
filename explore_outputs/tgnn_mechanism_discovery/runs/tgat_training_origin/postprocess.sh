#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_training_origin
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
while true; do
  if [ -f "$run_dir/reddit_diagnose_none/status" ]; then
    status=$(<"$run_dir/reddit_diagnose_none/status")
    if [ "$status" = SUCCEEDED ]; then break; fi
    if [ "$status" = FAILED ]; then echo 'Reddit diagnostic failed; postprocessing stopped'; exit 1; fi
  fi
  sleep 2
done
"$python_bin" "$run_dir/audit.py" > "$run_dir/audit_output.txt" 2>&1
"$python_bin" "$run_dir/write_report.py"
"$python_bin" "$run_dir/write_docs.py"
sacct -j 26388,26389_0,26393_1,26393_2,26393_3,26393_4,26393_5,26396,26397 --format=JobID,JobName,State,ExitCode,Elapsed,AllocCPUS,MaxRSS -P > "$run_dir/job_accounting.txt"
sacct -j 26389,26390,26391 --format=JobID,JobName,State,ExitCode,Elapsed,AllocCPUS,MaxRSS -P > "$run_dir/cancelled_job_accounting.txt"
"$python_bin" "$run_dir/final_checks.py" > "$run_dir/final_checks_output.txt" 2>&1
cat "$run_dir/final_checks_output.txt"
