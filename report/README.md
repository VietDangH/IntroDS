# Report sources

[Read the finished PDF](../output/pdf/Group12_Data_Science_Report.pdf) · [Repository guide](../README.md)

The document uses a single A4 column and a 166 mm text block. It adapts the supplied [report style and drawing helpers](https://github.com/toanmtran/dissecting-multi-head-attention/tree/28edbd53386749e63667e0cde8f209da9c00d052/report). The original diagrams use the panel lettering, restrained colors and direct labels of Simon J. D. Prince's *Understanding Deep Learning*. The diagram sources are specific to this study.

## Build

Use XeLaTeX and BibTeX with Latin Modern, natbib, microtype, titlesec, booktabs, caption and the other standard packages loaded in [report-style.tex](report-style.tex). Source Sans 3 is included with its [font license](fonts/OFL.txt). The prebuilt vector figures allow compilation without Python plotting packages or the original data.

```sh
python report/build.py
```

The script runs XeLaTeX, BibTeX and two more XeLaTeX passes. After checking the log, it copies the final PDF to `output/pdf/`. In an online LaTeX editor, use this directory as the project root, select `main.tex` and choose XeLaTeX.

## Edit

- [main.tex](main.tex) covers the introduction through the methods. [results.tex](results.tex) contains results, conclusions and source links.
- [metadata.tex](metadata.tex) sets the title and running header. [references.bib](references.bib) supplies the bibliography.
- [figures.py](figures.py) draws the 12 multi-panel figures in [figures](figures/). Each diagram has an SVG for editing and a PDF for printing. The script uses [report_art.py](report_art.py) and the [numerical records](../results/README.md). Several panels use explicitly labeled illustrative calculations.
- To change a figure persistently, edit the drawing code. Regeneration replaces both formats. Review the typeset tables and text separately when changing numerical inputs.

```sh
python -m pip install -r report/requirements.txt
python report/build.py --figures
```
