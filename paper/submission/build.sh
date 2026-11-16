#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg
python3 scripts/derive_data.py
python3 scripts/plot_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -jobname=TideKV main.tex
python3 scripts/audit_artifact.py
