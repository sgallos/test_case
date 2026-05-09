# Build the paper and supplement with latexmk; regenerate figures via
# scripts/generate_all_figures.py from the project root.

PAPER       := main
SUPPLEMENT  := supplement
LATEXMK     := latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error
FIGURES     := $(wildcard figures/*.pdf)
PROJECT_ROOT := $(realpath $(CURDIR)/..)

.PHONY: all pdf supplement figures clean distclean

all: pdf supplement

pdf: $(FIGURES)
	$(LATEXMK) $(PAPER).tex

supplement: $(FIGURES)
	$(LATEXMK) $(SUPPLEMENT).tex

figures:
	cd $(PROJECT_ROOT) && uv run python scripts/generate_all_figures.py

clean:
	$(LATEXMK) -c $(PAPER).tex
	$(LATEXMK) -c $(SUPPLEMENT).tex

distclean:
	$(LATEXMK) -C $(PAPER).tex
	$(LATEXMK) -C $(SUPPLEMENT).tex
