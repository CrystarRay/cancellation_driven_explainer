#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
./run.sh source/analysis.py
./run.sh source/profile_tables.py
./run.sh source/functional_audit.py
./run.sh source/figures.py
./run.sh source/publish.py
./run.sh source/finish.py
./run.sh source/slide_figures.py
./source/build_pdf.sh
./run.sh source/final_check.py
