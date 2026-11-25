#!/usr/bin/env bash
# Build both editable LaTeX sources; keep temporary TeX products out of the deliverable.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/report" "$work/slides"
cd "$project/report"
latex=(pdflatex -interaction=nonstopmode -halt-on-error)
for pass in 1 2 3; do
    "${latex[@]}" -output-directory="$work/report" -jobname=report main.tex >"$work/paper-build.log" || { tail -30 "$work/paper-build.log"; exit 1; }
    if [[ $pass = 1 ]]; then
        (cd "$work/report" && BIBINPUTS="$project/report:" bibtex report)
    fi
done
cd "$project/slides"
for pass in 1 2; do
    "${latex[@]}" -output-directory="$work/slides" presentation.tex >"$work/deck-build.log" || { tail -30 "$work/deck-build.log"; exit 1; }
done
if grep -E 'Overfull|undefined (on input|references)|Citation .* undefined' "$work"/{report/report,slides/presentation}.log; then
    echo 'Review typesetting warnings before distribution.' >&2
    exit 1
fi
cp "$work/report/report.pdf" "$project/report/report.pdf"
cp "$work/slides/presentation.pdf" "$project/slides/presentation.pdf"
