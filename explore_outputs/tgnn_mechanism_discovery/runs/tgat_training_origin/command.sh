#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
dataset=$1
stage=$2
seed=${3:-none}
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_training_origin/${dataset}_${stage}_${seed}
mkdir -p "$run_dir"
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
script=explore_outputs/tgnn_mechanism_discovery/runs/tgat_training_origin/experiment.py
trap 'rc=$?; echo "$rc" > "$run_dir/exit_code"; if [ "$rc" -eq 0 ]; then echo SUCCEEDED > "$run_dir/status"; else echo FAILED > "$run_dir/status"; fi' EXIT
echo RUNNING > "$run_dir/status"
"$python_bin" -m pip freeze > "$run_dir/environment.txt"
if [ "$stage" = train ]; then
  "$python_bin" "$script" train --dataset "$dataset" --seed "$seed"
elif [ "$stage" = diagnose ]; then
  "$python_bin" "$script" diagnose --dataset "$dataset"
else
  exit 2
fi
