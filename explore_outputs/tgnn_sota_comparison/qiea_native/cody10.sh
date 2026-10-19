#!/bin/bash
#SBATCH --job-name=cody-qiea10
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/runs/cody_qiea_pilot10_%j.log
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/home/chenruizhang/.conda/envs/TemGX/bin/python explore_outputs/tgnn_sota_comparison/qiea_native/cody_bridge.py --plan explore_outputs/tgnn_sota_comparison/runs/qiea_native_deletion_pilot10_v2/plan.json --output explore_outputs/tgnn_sota_comparison/runs/qiea_native_deletion_pilot10_v2/cody
