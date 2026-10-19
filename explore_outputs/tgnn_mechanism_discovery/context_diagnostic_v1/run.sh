#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
run_dir=explore_outputs/tgnn_mechanism_discovery/context_diagnostic_v1
trap 'rc=$?; echo "$rc" > "$run_dir/exit_code"; if [ "$rc" -eq 0 ]; then echo COMPLETE > "$run_dir/status"; else echo FAILED > "$run_dir/status"; fi' EXIT
echo PREPARING > "$run_dir/status"
"$python_bin" -m pip freeze > "$run_dir/environment.txt"
for dataset in wikipedia reddit; do
    "$python_bin" "$run_dir/experiment.py" plan --dataset "$dataset"
    "$python_bin" "$run_dir/experiment.py" smoke --dataset "$dataset"
done
"$python_bin" "$run_dir/experiment.py" freeze
echo BASELINE_FEATURES > "$run_dir/status"
for dataset in wikipedia reddit; do
    for cohort in development confirmation; do
        "$python_bin" "$run_dir/experiment.py" features --dataset "$dataset" --cohort "$cohort"
    done
    "$python_bin" "$run_dir/experiment.py" outcomes --dataset "$dataset" --cohort development
done
echo FIT_AND_LOCK > "$run_dir/status"
"$python_bin" "$run_dir/analyze.py" fit
echo CONFIRMATION > "$run_dir/status"
for dataset in wikipedia reddit; do
    "$python_bin" "$run_dir/experiment.py" outcomes --dataset "$dataset" --cohort confirmation
done
echo AUDITING > "$run_dir/status"
"$python_bin" "$run_dir/analyze.py" audit
"$python_bin" "$run_dir/analyze.py" report
