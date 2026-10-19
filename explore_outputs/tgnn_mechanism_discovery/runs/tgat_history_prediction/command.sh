#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_history_prediction
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
trap 'rc=$?; echo "$rc" > "$run_dir/exit_code"; if [ "$rc" -eq 0 ]; then echo SUCCEEDED > "$run_dir/status"; else echo FAILED > "$run_dir/status"; fi' EXIT
echo RUNNING > "$run_dir/status"
"$python_bin" -m pip freeze > "$run_dir/environment.txt"
"$python_bin" tests/run_tests.py > "$run_dir/tests.txt"
for dataset in wikipedia reddit; do
  "$python_bin" -m sampling_cliff.history_prediction prepare --dataset "$dataset"
done
"$python_bin" -m sampling_cliff.history_prediction lock
for dataset in wikipedia reddit; do
  "$python_bin" -m sampling_cliff.history_prediction evaluate --dataset "$dataset" --count 2 --smoke
done
for dataset in wikipedia reddit; do
  "$python_bin" -m sampling_cliff.history_prediction evaluate --dataset "$dataset"
done
"$python_bin" -m sampling_cliff.history_prediction analyze > "$run_dir/analysis_output.json"
