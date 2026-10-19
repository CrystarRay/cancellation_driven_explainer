#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_training_factors
dataset=$1
trap 'rc=$?; echo "$rc" > "$run_dir/${dataset}_exit_code"; if [ "$rc" -eq 0 ]; then echo SUCCEEDED > "$run_dir/${dataset}_status"; else echo FAILED > "$run_dir/${dataset}_status"; fi' EXIT
echo RUNNING > "$run_dir/${dataset}_status"
/home/chenruizhang/.conda/envs/TemGX/bin/python -m pip freeze > "$run_dir/${dataset}_environment.txt"
/home/chenruizhang/.conda/envs/TemGX/bin/python "$run_dir/experiment.py" run --dataset "$dataset"
