#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/home/chenruizhang/.conda/envs/TemGX/bin/python explore_outputs/tgnn_sota_comparison/cross_model_v2/audit.py
