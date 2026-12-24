# main.pdf builds from the committed numbers.tex and figures; nothing here needs a GPU.
PYTHON ?= python
FIGS := $(notdir $(wildcard figs/fig_*.py))

all: main.pdf

main.pdf: main.tex refs.bib numbers.tex $(wildcard figs/out/*.pdf)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

check:    # recompute the paper's numbers from results/ and compare with numbers.tex
	cd .. && $(PYTHON) -m pacache.analysis.paper_numbers --check

numbers:  # rewrite numbers.tex; needs the raw logs (results_raw/)
	cd .. && $(PYTHON) -m pacache.analysis.paper_numbers

figures:  # redraw the figures; needs the archfig drawing toolkit, which is not in this repository
	cd figs && for f in $(FIGS); do archfig run $$f || exit 1; done

clean:
	latexmk -C main.tex

.PHONY: all check numbers figures clean
