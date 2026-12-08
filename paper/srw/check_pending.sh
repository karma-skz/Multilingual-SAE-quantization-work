#!/usr/bin/env bash
# Fails while any \pending or \todo is still used in the paper sources (definitions in macros.tex excluded).
set -euo pipefail
dir="${1:?paper dir}"; here="$(cd -- "$(dirname -- "$0")" && pwd)"
hits=$(grep -n -E '\\(pending|todo)\{' "$dir"/*.tex "$here/shared/numbers.tex" | grep -v newcommand\{\\\\pending || true)
hits=$(printf '%s\n' "$hits" | grep -v -E 'newcommand\{\\(pending|todo)\}' | sed '/^$/d' || true)
if [[ -n "$hits" ]]; then printf '%s\n' "$hits"; echo "PENDING CHECK FAILED ($(printf '%s\n' "$hits" | wc -l) items)"; exit 1; fi
echo "pending check ok"
