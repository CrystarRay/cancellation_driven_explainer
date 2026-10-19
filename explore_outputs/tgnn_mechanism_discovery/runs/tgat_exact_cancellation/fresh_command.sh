#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
dataset=$1
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_exact_cancellation/${dataset}_fresh
mkdir -p "$run_dir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
trap 'rc=$?; echo "$rc" > "$run_dir/exit_code"; if [ "$rc" -eq 0 ]; then echo SUCCEEDED > "$run_dir/status"; else echo FAILED > "$run_dir/status"; fi' EXIT
echo PREPARING > "$run_dir/status"
"$python_bin" -m pip freeze > "$run_dir/environment.txt"
"$python_bin" -m sampling_cliff.cancellation_prediction prepare --dataset "$dataset"
echo WAITING_FOR_PREDICTION_LOCK > "$run_dir/status"
while [ ! -f explore_outputs/tgnn_mechanism_discovery/results/tgat_cancellation_condition_lock.json ]; do sleep 2; done
echo EVALUATING > "$run_dir/status"
"$python_bin" -m sampling_cliff.cancellation_prediction evaluate --dataset "$dataset" --smoke
"$python_bin" -m sampling_cliff.cancellation_prediction evaluate --dataset "$dataset"
