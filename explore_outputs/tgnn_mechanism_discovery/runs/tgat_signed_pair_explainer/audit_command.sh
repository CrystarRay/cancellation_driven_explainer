#!/usr/bin/env bash
set -euo pipefail
cd /home/chenruizhang/projects/new_direction_for_tgnn
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/chenruizhang/.conda/envs/TemGX/bin/python explore_outputs/tgnn_mechanism_discovery/runs/tgat_signed_pair_explainer/audit.py
