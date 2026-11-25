#!/usr/bin/env bash
set -eu
cache_dir="${FEX4_PUBLISHED_CACHE:-$HOME/.cache/fex4_published_solver}"
mkdir -p "$cache_dir"
url=https://raw.githubusercontent.com/ds-jrg/TGNNSHAP/509fdbff363c1023dc6ce54d43f97db0d4a20ac1/Explainers/Shapley4TGNN/Explainer.py
curl --fail --location --silent --show-error "$url" -o "$cache_dir/author_explainer.py"
expected=b2abffd90fa8dd52be2d26f7211f80b5a0e44243da60715fa8b2837d77f1ed89
echo "$expected  $cache_dir/author_explainer.py" | sha256sum --check
uv pip install --python "${FEX4_PYTHON:-/home/chenruizhang/.conda/envs/TemGX/bin/python}" --target "$cache_dir/deps" --no-deps   'shap==0.47.2' 'numba==0.61.2' 'llvmlite==0.44.0' 'cloudpickle==3.1.1' 'slicer==0.0.8'
