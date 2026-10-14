#!/usr/bin/env bash
set -uo pipefail

run_dir="explore_outputs/tgnn_mechanism_discovery/runs/wikipedia_full_panel100"
base="explore_outputs/tgnn_mechanism_discovery/results/wikipedia_full_panel100.json"
localization="explore_outputs/tgnn_mechanism_discovery/results/wikipedia_full_panel100_localization.json"
fixed="explore_outputs/tgnn_mechanism_discovery/results/wikipedia_full_panel100_fixed_window.json"
printf '%s\n' RUNNING > "${run_dir}/status.tmp"
mv "${run_dir}/status.tmp" "${run_dir}/status"
printf '%s\n' "$$" > "${run_dir}/pid"

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=src
python_bin="/home/chenruizhang/.conda/envs/TemGX/bin/python"

"${python_bin}" -m sampling_cliff.cli \
  --config configs/wikipedia_full_panel.yaml --output "${base}"
rc=$?
if [[ ${rc} -eq 0 ]]; then
  "${python_bin}" -m sampling_cliff.localize_mechanism \
    --config configs/wikipedia_full_panel.yaml --input "${base}" \
    --output "${localization}"
  rc=$?
fi
if [[ ${rc} -eq 0 ]]; then
  "${python_bin}" -m sampling_cliff.fixed_window_diagnostic \
    --config configs/wikipedia_full_panel.yaml --input "${base}" \
    --localization "${localization}" --count 100 --output "${fixed}"
  rc=$?
fi
if [[ ${rc} -eq 0 ]]; then
  for artifact in "${base}" "${localization}" "${fixed}"; do
    "${python_bin}" -m json.tool "${artifact}" >/dev/null || rc=$?
  done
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
