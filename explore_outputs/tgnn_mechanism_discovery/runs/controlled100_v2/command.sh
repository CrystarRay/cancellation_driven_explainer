#!/usr/bin/env bash
set -uo pipefail

run_dir="explore_outputs/tgnn_mechanism_discovery/runs/controlled100_v2"
output="explore_outputs/tgnn_mechanism_discovery/results/wikipedia_controlled_subtree100.json"
printf '%s\n' RUNNING > "${run_dir}/status.tmp"
mv "${run_dir}/status.tmp" "${run_dir}/status"
printf '%s\n' "$$" > "${run_dir}/pid"

env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=src \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.controlled_subtree_experiment \
  --config configs/wikipedia_batch.yaml \
  --input explore_outputs/tgnn_mechanism_discovery/results/wikipedia_batch100.json \
  --count 100 \
  --output "${output}"
rc=$?
if [[ ${rc} -eq 0 ]]; then
  /home/chenruizhang/.conda/envs/TemGX/bin/python -m json.tool "${output}" >/dev/null
  rc=$?
fi
printf '%s\n' "${rc}" > "${run_dir}/exit_code.tmp"
mv "${run_dir}/exit_code.tmp" "${run_dir}/exit_code"
if [[ ${rc} -eq 0 ]]; then
  printf '%s\n' SUCCEEDED > "${run_dir}/status.tmp"
else
  printf '%s\n' FAILED > "${run_dir}/status.tmp"
fi
mv "${run_dir}/status.tmp" "${run_dir}/status"
exit "${rc}"
