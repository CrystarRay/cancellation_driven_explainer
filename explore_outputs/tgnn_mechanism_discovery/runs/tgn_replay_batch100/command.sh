#!/usr/bin/env bash
set -uo pipefail
run_dir="explore_outputs/tgnn_mechanism_discovery/runs/tgn_replay_batch100"
output="explore_outputs/tgnn_mechanism_discovery/results/tgn_replay_batch100.json"
printf '%s\n' RUNNING > "${run_dir}/status.tmp"; mv "${run_dir}/status.tmp" "${run_dir}/status"
printf '%s\n' "$$" > "${run_dir}/pid"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=src
python_bin="/home/chenruizhang/.conda/envs/TemGX/bin/python"
"${python_bin}" -m sampling_cliff.tgn_batch_cli \
  --config configs/tgn_wikipedia_batch100.yaml --output "${output}"
rc=$?
if [[ ${rc} -eq 0 ]]; then "${python_bin}" -m json.tool "${output}" >/dev/null; rc=$?; fi
printf '%s\n' "${rc}" > "${run_dir}/exit_code.tmp"; mv "${run_dir}/exit_code.tmp" "${run_dir}/exit_code"
if [[ ${rc} -eq 0 ]]; then printf '%s\n' SUCCEEDED > "${run_dir}/status.tmp"; else printf '%s\n' FAILED > "${run_dir}/status.tmp"; fi
mv "${run_dir}/status.tmp" "${run_dir}/status"; exit "${rc}"
