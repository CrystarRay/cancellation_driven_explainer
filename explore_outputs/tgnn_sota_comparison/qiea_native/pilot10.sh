#!/bin/bash
#SBATCH --job-name=qiea-native10
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/runs/qiea_native_pilot10_%j.log
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
qiea_python=/home/chenruizhang/.conda/envs/TemGX/bin/python
qiea_plan=explore_outputs/tgnn_sota_comparison/runs/qiea_native_deletion_pilot10_v2/plan.json
for method in qiea ours greedy random; do
  "$qiea_python" explore_outputs/tgnn_sota_comparison/qiea_native/run.py --method "$method" --plan "$qiea_plan" --output "explore_outputs/tgnn_sota_comparison/runs/qiea_native_deletion_pilot10_v2/$method"
done
