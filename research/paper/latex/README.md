# LaTeX version of the paper (TMLR style)

`../PAPER_v1.md` remains the single source. `md2tex.py` converts it to `body.tex`, so edit the Markdown and
rebuild; do not edit `body.tex` by hand.

    ./build.sh      # body.tex, main_tmlr.pdf, main_arxiv.pdf, arxiv_src.tar.gz

- `main_tmlr.tex`: TMLR submission. Anonymous; tmlr.sty hides authors and prints the "Under review" header.
- `main_arxiv.tex`: arXiv preprint (`[preprint]` option: author block, no TMLR header). The author block is a
  placeholder: fill it in before posting.
- `arxiv_src.tar.gz`: self-contained arXiv upload (tex, .bbl, style files, figures). Tested to compile
  standalone with pdflatex.
- `references.bib`: the paper's 14 references, with full author names checked against arXiv/PNAS
  (`../AUDIT_LOG.md`, v1.5 addendum).
- Venue toggle: `\newif\iftmlr` is set in each main file (`\tmlrtrue` for TMLR, `\tmlrfalse` for arXiv). The TMLR
  build says "supplementary material" in place of "repository" (`\repolink` in `preamble.tex`) and adds a Broader
  Impact Statement before the References (`BROADER_IMPACT` in `md2tex.py`).
- Table layouts: per-table sizes and column specs live in `LAYOUT` in `md2tex.py`. Never edit `tmlr.sty`.
- `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty`: official style files from github.com/JmlrOrg/tmlr-style-file
  (`LICENSE-tmlr-style`).
- Figures are read from `../figs/` (built by `../make_figs.py`).

Conversion check: every number in the Markdown body (553 unique tokens; DOI and arXiv identifiers are in `references.bib`) appears in
`body.tex`, and the PDFs contain no unresolved references.
