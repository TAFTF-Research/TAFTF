#!/bin/sh
# Rebuild every figure PDF from its TikZ/pgfplots source. Needs only pdfLaTeX.
set -e
cd "$(dirname "$0")"
for f in fig1_protocol fig2_factor fig3_paired fig4_leakage fig5_poisoning; do
  pdflatex -interaction=nonstopmode -halt-on-error "$f.tex" >/dev/null
  rm -f "$f.aux" "$f.log" "$f.out"; echo "built $f.pdf"
done
