LATEX := pdflatex
BIBTEX := bibtex

name := comp-3411-final-project
in := $(name).tex
bib := refs.bib
out := $(name).pdf
aux_exts := aux bbl blg log nav out snm toc

.PHONY: all clean aux-clean

all: $(out)

$(out): $(in) $(bib)
	$(LATEX) "$(in)"
	$(BIBTEX) "$(name)"
	$(LATEX) "$(in)"
	$(LATEX) "$(in)"
	@$(MAKE) aux-clean

clean:
	@$(MAKE) aux-clean
	@rm -f "$(out)"

aux-clean:
	@for ext in $(aux_exts); do rm -f "$(name).$${ext}"; done
