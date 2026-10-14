#!/usr/bin/env bash
set -uo pipefail
run_dir="explore_outputs/tgnn_mechanism_discovery/runs/reddit_full_panel_patch20"
base="explore_outputs/tgnn_mechanism_discovery/results/reddit_full_panel100.json"
content="explore_outputs/tgnn_mechanism_discovery/results/reddit_full_panel_content20.json"
subtree="explore_outputs/tgnn_mechanism_discovery/results/reddit_full_panel_subtree20.json"
printf '%s\n' RUNNING > "${run_dir}/status.tmp"; mv "${run_dir}/status.tmp" "${run_dir}/status"
printf '%s\n' "$$" > "${run_dir}/pid"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=src
python_bin="/home/chenruizhang/.conda/envs/TemGX/bin/python"
"${python_bin}" -m sampling_cliff.component_patching \
  --config configs/reddit_full_panel.yaml --input "${base}" --count 20 \
  --patches neighbor_subtree_representation --output "${content}"
rc=$?
if [[ ${rc} -eq 0 ]]; then
  "${python_bin}" -m sampling_cliff.subtree_experiment \
    --config configs/reddit_full_panel.yaml --input "${base}" \
    --reference "${content}" --count 20 \
    --patches lower_edge_and_time lower_edge_time_and_mask \
    --output "${subtree}"
  rc=$?
fi
if [[ ${rc} -eq 0 ]]; then
  "${python_bin}" -m json.tool "${content}" >/dev/null && \
  "${python_bin}" -m json.tool "${subtree}" >/dev/null
  rc=$?
fi
printf '%s\n' "${rc}" > "${run_dir}/exit_code.tmp"; mv "${run_dir}/exit_code.tmp" "${run_dir}/exit_code"
if [[ ${rc} -eq 0 ]]; then printf '%s\n' SUCCEEDED > "${run_dir}/status.tmp"; else printf '%s\n' FAILED > "${run_dir}/status.tmp"; fi
mv "${run_dir}/status.tmp" "${run_dir}/status"; exit "${rc}"
