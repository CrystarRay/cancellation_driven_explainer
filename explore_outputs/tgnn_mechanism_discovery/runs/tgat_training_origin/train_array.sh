#!/usr/bin/env bash
set -euo pipefail
seeds=(101 202 303)
if [ "$SLURM_ARRAY_TASK_ID" -lt 3 ]; then dataset=wikipedia; else dataset=reddit; fi
seed=${seeds[$((SLURM_ARRAY_TASK_ID % 3))]}
exec bash /home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_mechanism_discovery/runs/tgat_training_origin/command.sh "$dataset" train "$seed"
