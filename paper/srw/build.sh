#!/usr/bin/env bash
# Build the paper:  bash paper/srw/build.sh   ->  paper/srw/eacl-long/final_paper.pdf
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$here/eacl-long"
# Optional per-user TeX cache (microtype, times, ...).
c="${ANLP_TEXMF_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/anlp-report-tools/texmf}"; [[ -d "$c" ]] && export TEXMFHOME="$c"
export TEXINPUTS="$here/shared//:" BIBINPUTS="$here/shared:" BSTINPUTS="$here/shared:"
mkdir -p build
run() { pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build final_paper.tex >build/pass$1.log 2>&1 || { tail -40 build/pass$1.log; exit 1; }; }
run 1; bibtex build/final_paper >build/bibtex.log 2>&1 || { cat build/bibtex.log; exit 1; }; run 2; run 3
cp build/final_paper.pdf final_paper.pdf
grep -E "Citation .* undefined|Reference .* undefined" build/pass3.log && echo "WARNING: undefined refs" || true
echo "Built final_paper.pdf ($(pdfinfo final_paper.pdf 2>/dev/null | awk '/Pages/{print $2}') pages)"
