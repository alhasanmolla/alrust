# SPDX-License-Identifier: MIT OR Apache-2.0
# make          build main.pdf (needs a LaTeX installation with latexmk)
# make assets   regenerate tables, numbers and figures from data/ (needs matplotlib)
# make arxiv    source package for an arXiv upload
.PHONY: all assets check arxiv clean
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
assets:
	python make_assets.py
check:
	python make_assets.py --check
arxiv: all
	tar -czf arxiv-source.tar.gz main.tex main.bbl refs.bib sections generated
clean:
	latexmk -C
	rm -f main.bbl arxiv-source.tar.gz
