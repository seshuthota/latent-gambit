#!/bin/sh
# Regenerate body.tex from ../PAPER_v1.md and build both PDFs, then an arXiv source tarball.
set -e
cd "$(dirname "$0")"
python3 md2tex.py
for m in main_tmlr main_arxiv; do
  pdflatex -interaction=nonstopmode -halt-on-error $m >/dev/null
  bibtex $m >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error $m >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error $m >/dev/null
done
rm -rf arxiv_src && mkdir arxiv_src
cp main_arxiv.tex preamble.tex body.tex main_arxiv.bbl tmlr.sty tmlr.bst fancyhdr.sty arxiv_src/
mkdir arxiv_src/figs && cp ../figs/f*.png arxiv_src/figs/
tar -czf arxiv_src.tar.gz -C arxiv_src .
echo "built main_tmlr.pdf main_arxiv.pdf arxiv_src.tar.gz"
