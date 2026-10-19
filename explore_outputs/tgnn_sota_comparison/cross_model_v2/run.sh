#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cross_python=/home/chenruizhang/.conda/envs/TemGX/bin/python
"$cross_python" explore_outputs/tgnn_sota_comparison/cross_model_v2/run.py --cell "$1" --cohort development --method corrected
"$cross_python" explore_outputs/tgnn_sota_comparison/cross_model_v2/run.py --cell "$1" --cohort confirmation --method corrected
