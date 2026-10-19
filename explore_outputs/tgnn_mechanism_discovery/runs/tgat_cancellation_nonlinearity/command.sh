#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
dataset=$1
split=$2
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_cancellation_nonlinearity/${dataset}_${split}
mkdir -p "$run_dir"
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
trap 'rc=$?; echo "$rc" > "$run_dir/exit_code"; if [ "$rc" -eq 0 ]; then echo SUCCEEDED > "$run_dir/status"; else echo FAILED > "$run_dir/status"; fi' EXIT
echo RUNNING > "$run_dir/status"
"$python_bin" -m pip freeze > "$run_dir/environment.txt"
"$python_bin" -m sampling_cliff.cancellation_nonlinearity evaluate --dataset "$dataset" --split "$split" --smoke
"$python_bin" -m sampling_cliff.cancellation_nonlinearity evaluate --dataset "$dataset" --split "$split"
