#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp "$here"/*.tex "$here"/*.bib "$work/"
cp -R "$here/artwork" "$work/"
cd "$work"
build() {
  latexmk "$1" -halt-on-error -interaction=nonstopmode "-jobname=$2" "$3.tex" > "$2.build" || { tail -45 "$2.build" >&2; return 1; }
}
build -pdf TideKV_ATC2027 main
build -xelatex TideKV_ATC2027_zh main_zh
build -pdf TideKV_Figures_en gallery-en
build -xelatex TideKV_Figures_zh gallery-zh
cp TideKV_*.pdf "$here/"

