#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_signed_pair_eligible_validation
dataset=$1
stage=$2
trap 'rc=$?; echo "$rc" > "$run_dir/${dataset}_${stage}_exit_code"; if [ "$rc" -eq 0 ]; then echo SUCCEEDED > "$run_dir/${dataset}_${stage}_status"; else echo FAILED > "$run_dir/${dataset}_${stage}_status"; fi' EXIT
echo RUNNING > "$run_dir/${dataset}_${stage}_status"
/home/chenruizhang/.conda/envs/TemGX/bin/python -m pip freeze > "$run_dir/${dataset}_${stage}_environment.txt"
/home/chenruizhang/.conda/envs/TemGX/bin/python "$run_dir/validation.py" "$stage" --dataset "$dataset"
