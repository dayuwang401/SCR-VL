#!/bin/bash
# Regenerate every number/figure, compile the paper and build the arXiv upload zip.
# Needs results/*.jsonl (per-question records, not part of the public release) for the first four steps;
# set SKIP_RESULTS=1 to compile from the committed paper/numbers.tex and paper/tables/ only.
set -e
cd "$(dirname "$0")/.."
if [ -z "$SKIP_RESULTS" ]; then
  source env.sh
  $PY scripts/make_summary.py > results/summary.txt
  $PY scripts/make_tables.py > /dev/null
  $PY scripts/make_figures.py
  $PY scripts/make_overview.py
  $PY scripts/make_teaser.py
fi
PYZ=${PY:-python3}
cd paper
if command -v ${TECTONIC:-tectonic} > /dev/null; then
  ${TECTONIC:-tectonic} -X compile main.tex --keep-logs --keep-intermediates
else
  pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
  bibtex main > /dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
fi
rm -rf arxiv && mkdir -p arxiv/tables arxiv/figures
cp main.tex numbers.tex main.bbl refs.bib icml2026.sty icml2026.bst fancyhdr.sty algorithm.sty algorithmic.sty arxiv/
cp tables/*.tex arxiv/tables/
cp figures/*.pdf arxiv/figures/
rm -f arxiv.zip && $PYZ -c "import shutil; shutil.make_archive('arxiv', 'zip', 'arxiv')"
echo "built paper/main.pdf and paper/arxiv.zip"
