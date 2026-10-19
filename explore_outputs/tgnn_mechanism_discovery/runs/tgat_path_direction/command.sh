#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_path_direction
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
trap 'rc=$?; echo "$rc" > "$run_dir/exit_code"; if [ "$rc" -eq 0 ]; then echo SUCCEEDED > "$run_dir/status"; else echo FAILED > "$run_dir/status"; fi' EXIT
echo RUNNING > "$run_dir/status"
"$python_bin" -m pip freeze > "$run_dir/environment.txt"
"$python_bin" tests/run_tests.py > "$run_dir/tests.txt"
for dataset in wikipedia reddit; do
  "$python_bin" -m sampling_cliff.path_direction select --dataset "$dataset"
done
for dataset in wikipedia reddit; do
  "$python_bin" -m sampling_cliff.path_direction prepare --dataset "$dataset"
done
"$python_bin" -m sampling_cliff.path_direction lock
for dataset in wikipedia reddit; do
  "$python_bin" -m sampling_cliff.path_direction evaluate --dataset "$dataset" --smoke
done
for dataset in wikipedia reddit; do
  "$python_bin" -m sampling_cliff.path_direction evaluate --dataset "$dataset"
done
"$python_bin" -m sampling_cliff.path_direction analyze > "$run_dir/analysis_output.json"
