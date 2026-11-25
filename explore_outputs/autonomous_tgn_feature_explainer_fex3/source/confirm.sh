#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/chenruizhang/.conda/envs/TemGX/bin/python
test -s candidate_lock.json
for seed in 11 29 47; do test -s contexts/seed"$seed"/test_qualification.json; done
pids=()
for seed in 11 29 47; do
  for shard in 0 1 2; do
    ("$py" source/run.py test base "$seed" --shards 3 --shard "$shard" && "$py" source/run.py test v1 "$seed" --shards 3 --shard "$shard") > "logs/test_${seed}_${shard}.log" 2>&1 &
    pids+=($!)
  done
  "$py" source/subgame.py test "$seed" > "logs/test_subgame_${seed}.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
