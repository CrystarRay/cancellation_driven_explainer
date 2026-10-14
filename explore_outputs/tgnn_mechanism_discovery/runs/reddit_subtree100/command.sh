#!/usr/bin/env bash
set -uo pipefail
run_dir="explore_outputs/tgnn_mechanism_discovery/runs/reddit_subtree100"
output="explore_outputs/tgnn_mechanism_discovery/results/reddit_subtree100.json"
printf '%s\n' RUNNING > "${run_dir}/status.tmp"; mv "${run_dir}/status.tmp" "${run_dir}/status"
printf '%s\n' "$$" > "${run_dir}/pid"
env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=src \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.subtree_experiment \
  --config configs/reddit_batch.yaml \
  --input explore_outputs/tgnn_mechanism_discovery/results/reddit_batch100.json \
  --reference explore_outputs/tgnn_mechanism_discovery/results/reddit_content100.json \
  --count 100 \
  --patches lower_edge_features lower_time_encodings lower_edge_and_time \
    lower_edge_time_and_mask \
  --output "${output}"
rc=$?
if [[ ${rc} -eq 0 ]]; then /home/chenruizhang/.conda/envs/TemGX/bin/python -m json.tool "${output}" >/dev/null; rc=$?; fi
printf '%s\n' "${rc}" > "${run_dir}/exit_code.tmp"; mv "${run_dir}/exit_code.tmp" "${run_dir}/exit_code"
if [[ ${rc} -eq 0 ]]; then printf '%s\n' SUCCEEDED > "${run_dir}/status.tmp"; else printf '%s\n' FAILED > "${run_dir}/status.tmp"; fi
mv "${run_dir}/status.tmp" "${run_dir}/status"; exit "${rc}"
