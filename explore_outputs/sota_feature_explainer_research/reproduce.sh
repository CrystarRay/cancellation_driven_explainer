#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
dest="${1:?pass a new empty workspace directory}"
mkdir "$dest"
dest="$(cd "$dest" && pwd)"
mkdir "$dest/explore_outputs"
for old in "$here"/../*; do
    [ "$(basename "$old")" = sota_feature_explainer_research ] || ln -s "$(realpath "$old")" "$dest/explore_outputs/$(basename "$old")"
done
p="$dest/explore_outputs/sota_feature_explainer_research"
mkdir -p "$p"/{runs,tables,locks,traces,figures}
cp -r "$here/source" "$here/run.sh" "$p/"
cd "$p"
./run.sh source/enroll_p.py
./run.sh source/reddit_p.py
./run.sh source/author_check.py
for seed in 11 29 47; do
    ./run.sh source/numerics_p.py dev "$seed"
    ./run.sh source/diagnose_p.py "$seed"
    ./run.sh source/breadth.py "$seed"
done
./run.sh source/select_problem.py
for seed in 11 29 47; do
    ./run.sh source/benchmark_p.py dev "$seed"
    ./run.sh source/anchored_p.py dev "$seed"
done
./run.sh source/freeze_p.py
for seed in 11 29 47; do
    ./run.sh source/numerics_p.py test "$seed"
    ./run.sh source/benchmark_p.py test "$seed"
    ./run.sh source/anchored_p.py test "$seed"
    ./run.sh source/independent_p.py "$seed"
done
./run.sh source/reddit_test.py
./run.sh source/verify_api.py
./run.sh source/stability_p.py
./run.sh source/supplement_p.py
./run.sh source/analysis_p.py
./run.sh source/extra_analysis.py
./run.sh source/figures_p.py
./run.sh source/report_p.py
./run.sh source/original_examples.py mem
S4_PYTHON="${P_SOTA_ARCHIVE:-/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison}/.venv-native/bin/python" ./run.sh source/original_examples.py shap
for s in 11 29 47 reddit; do ./run.sh source/export_worlds.py "$s"; done
./run.sh source/release_p.py
