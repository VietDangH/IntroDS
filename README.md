# Ranking Scientific Papers

**Group 12 · IT4142E – Introduction to Data Science · Class 176080**

[Report (PDF)](docs/Group12_Data_Science_Report.pdf) · [Slides (PowerPoint)](docs/Group12_Slides.pptx) · [Data and collection](data/README.md) · [Results](data/results/README.md)

We use titles, abstracts and citation links from 130,855 papers to answer three different questions. Each task folder contains its implementation and a guide with commands to run it.

| Task | Input | Output |
| --- | --- | --- |
| [1. Rank influential papers](task1_influence/) | Citation graph through 2025 | Global, peer-group and five-year rankings |
| [2. Recommend draft references](task2_references/) | A draft title, abstract and year | Up to ten papers for the author to consider citing |
| [3. Build a reading list](task3_reading_lists/) | A topic phrase | Fifteen relevant and influential papers selected from 750 candidates |

## Getting started

The report, slides and saved results can be read without installing anything. To run the code, use Python 3.11 or 3.12 in a virtual environment and run commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m citations --help
python -m citations topic-eval task3_reading_lists/example_survey.jsonl
```

The last command scores a small example with two survey directions. It needs no downloads. For a full run, follow the [data guide](data/README.md) and put the release in `data/raw/`. Run `python -m citations audit --check` to verify the three files.

Install `requirements-encoders.txt` for the pretrained encoders used in the final pipelines. The [Task 2 guide](task2_references/README.md) covers its additional training dependencies. Generated indexes, models and run outputs belong in `artifacts/` and stay local.
