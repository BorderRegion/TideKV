#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg
python3 scripts/prepare_tables.py
python3 scripts/plot_figures_zh.py
latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error -jobname=TideKV_Chinese_88 main_zh.tex
python3 scripts/audit_translation.py
