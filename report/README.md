# Report sources

[Read the finished PDF](../output/pdf/Group12_Data_Science_Report.pdf) · [Repository guide](../README.md)

The report uses a single 166 mm column on A4 paper. The type settings and drawing helpers come from the [earlier report on attention heads](https://github.com/toanmtran/dissecting-multi-head-attention/tree/28edbd53386749e63667e0cde8f209da9c00d052/report). The figures use the palette of [Understanding Deep Learning](https://github.com/udlbook/udlbook/tree/main/PDFFigures) by Simon J. D. Prince.

## Build

On Overleaf, upload the complete source ZIP as a new project. Set the main document to **main.tex** and the compiler to **XeLaTeX** for the released layout. The source also compiles with **pdfLaTeX**, which can change line and page breaks.

For a local build, make XeLaTeX and BibTeX available on your PATH. The prebuilt vector figures allow compilation without Python plotting packages or the original data. Run the following from the repository root.

```sh
python report/build.py
```

The script runs XeLaTeX, BibTeX and two more XeLaTeX passes. After checking the log, it copies the final PDF to `output/pdf/`. In an online LaTeX editor, use this directory as the project root, select `main.tex` and choose XeLaTeX.

## Edit

- [main.tex](main.tex) introduces the three problems and reviews related work. [collection.tex](collection.tex) describes the data and defines the tasks. [influence.tex](influence.tex) develops the graph measures. [recommendation.tex](recommendation.tex) describes how to find references for a draft and select papers for a topic. [results.tex](results.tex) contains the evaluation and conclusion.
- [metadata.tex](metadata.tex) sets the title, byline and running header. [references.bib](references.bib) supplies the bibliography.
- [figures.py](figures.py) builds 22 figures in report order. [mechanisms.py](mechanisms.py) and [walkthroughs.py](walkthroughs.py) draw the worked examples, including [PageRank](figures/pagerank.pdf), [anchor votes](figures/support.pdf) and [subtopic matching](figures/matching.pdf). [measurements.py](measurements.py) plots the [study results](../results/README.md). They share [drawing primitives](report_art.py) and [figure utilities](figure_tools.py).
- Each figure has a print PDF and an editable SVG in [figures](figures/). Regeneration replaces both files. For a single figure, run `python report/figures.py credit` with the name used in the LaTeX source.

```sh
python -m pip install -r report/requirements.txt
python report/build.py --figures
```
