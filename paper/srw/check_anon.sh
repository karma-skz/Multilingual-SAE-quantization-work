#!/usr/bin/env bash
# Fails if the PDF text reveals authors, institute or project URLs.
set -euo pipefail
pdf="${1:?pdf}"
[[ -s "$pdf" ]] || { echo "ANON CHECK FAILED: $pdf missing"; exit 1; }
txt=$(pdftotext "$pdf" -) || { echo "ANON CHECK FAILED: pdftotext error"; exit 1; }
if printf '%s\n' "$txt" | grep -n -i -E 'hemang|shardul|shrinivas|eashaan|thakur|nikhita|iiit|hyderabad|github|huggingface|wandb|karma|always-late|TH4KUR'; then
  echo "ANON CHECK FAILED: $pdf"; exit 1; fi
echo "anon check ok: $pdf"
