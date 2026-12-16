# An Empirical Analysis of Visit Context and Review Outcomes in Online Reviews of Korean Tourist Attractions

Extended abstract (ACM CHI / `acmart` `sigconf` format) with the figures and the code
that generates them.

## Contents

- `proyecto_naver_chi.tex` — extended abstract source (LaTeX)
- `proyecto_naver_chi.pdf` — compiled abstract
- `refs.bib` — bibliography
- `figures/` — figures used in the abstract (forest plots, ROC, rating distribution, confusion matrix)
- `figures/scripts/` — Python scripts that generate the figures

## Build

```bash
pdflatex proyecto_naver_chi
bibtex   proyecto_naver_chi
pdflatex proyecto_naver_chi
pdflatex proyecto_naver_chi
```
