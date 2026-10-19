#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
run_dir=explore_outputs/tgnn_mechanism_discovery/runs/tgat_why_paths
base=explore_outputs/tgnn_mechanism_discovery/results
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python_bin=/home/chenruizhang/.conda/envs/TemGX/bin/python
trap 'rc=$?; echo "$rc" > "$run_dir/exit_code"; if [ "$rc" -eq 0 ]; then echo SUCCEEDED > "$run_dir/status"; else echo FAILED > "$run_dir/status"; fi' EXIT
echo RUNNING > "$run_dir/status"
"$python_bin" -m pip freeze > "$run_dir/environment.txt"
for dataset in wikipedia reddit; do
  "$python_bin" -m sampling_cliff.tgat_why \
    --input "$base/${dataset}_joint_patch100.json" \
    --config "configs/${dataset}_full_panel.yaml" \
    --output "$base/${dataset}_root_factorial_reanalysis.json" --reanalyze-existing
  "$python_bin" -m sampling_cliff.tgat_why \
    --input "$base/${dataset}_joint_patch100.json" \
    --config "configs/${dataset}_full_panel.yaml" --count 3 \
    --output "$base/${dataset}_why_paths_smoke3.json"
done
for dataset in wikipedia reddit; do
  "$python_bin" -m sampling_cliff.tgat_why \
    --input "$base/${dataset}_joint_patch100.json" \
    --config "configs/${dataset}_full_panel.yaml" --count 100 \
    --output "$base/${dataset}_why_paths100.json"
done
