#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
dataset=$1
stage=$2
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_history_coherence/${dataset}_${stage}
mkdir -p "$run_dir"
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
script=explore_outputs/tgnn_mechanism_discovery/runs/tgat_history_coherence/experiment.py
trap 'rc=$?; echo "$rc" > "$run_dir/exit_code"; if [ "$rc" -eq 0 ]; then echo SUCCEEDED > "$run_dir/status"; else echo FAILED > "$run_dir/status"; fi' EXIT
echo RUNNING > "$run_dir/status"
"$python_bin" -m pip freeze > "$run_dir/environment.txt"
if [ "$stage" = prepare ]; then
  "$python_bin" "$script" prepare --dataset "$dataset"
elif [ "$stage" = evaluate ]; then
  "$python_bin" "$script" evaluate --dataset "$dataset" --smoke
  "$python_bin" "$script" evaluate --dataset "$dataset"
else
  exit 2
fi
