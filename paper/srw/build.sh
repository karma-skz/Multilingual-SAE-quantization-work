#!/usr/bin/env bash
# Usage: bash paper/srw/build.sh eacl-short|naacl-long
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"; which="${1:?eacl-short or naacl-long}"
cd "$here/$which"
# Same optional per-user TeX cache as paper/course-report/build.sh (microtype, times, ...).
c="${ANLP_TEXMF_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/anlp-report-tools/texmf}"; [[ -d "$c" ]] && export TEXMFHOME="$c"
export TEXINPUTS="$here/shared//:" BIBINPUTS="$here/shared:" BSTINPUTS="$here/shared:"
mkdir -p build
run() { pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build main.tex >build/pass$1.log 2>&1 || { tail -40 build/pass$1.log; exit 1; }; }
run 1; bibtex build/main >build/bibtex.log 2>&1 || { cat build/bibtex.log; exit 1; }; run 2; run 3
cp build/main.pdf main.pdf
grep -E "Citation .* undefined|Reference .* undefined" build/pass3.log && echo "WARNING: undefined refs" || true
echo "Built $which/main.pdf ($(pdfinfo main.pdf 2>/dev/null | awk '/Pages/{print $2}') pages total)"
