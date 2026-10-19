#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
combination_python=/home/chenruizhang/.conda/envs/TemGX/bin/python
combination_root=explore_outputs/tgnn_sota_comparison/runs/qiea_combination_v1
"$combination_python" explore_outputs/tgnn_sota_comparison/combination_v1/experiment.py --run "$combination_root" --cohort "$1"
if [ "$1" = validation ]; then
  "$combination_python" explore_outputs/tgnn_sota_comparison/combination_v1/baselines.py "$combination_root"
fi
