#!/bin/bash
set -euo pipefail
export TZ=UTC SOURCE_DATE_EPOCH=1797465600 FORCE_SOURCE_DATE=1 LC_ALL=C.UTF-8
cd "${1:-.}"
latexmk -interaction=nonstopmode -halt-on-error -pdf main.tex >build.log 2>&1 || { tail -36 build.log; exit 1; }
pdftotext -layout main.pdf main.txt
sha256sum main.pdf
pdfinfo main.pdf | grep Pages
grep -E 'Overfull|Underfull|Warning|undefined' main.log | head -30 || :
