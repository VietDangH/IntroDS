# Ranking Scientific Papers

**Group 12 · Introduction to Data Science · Semester 20261**

[Read the report](output/pdf/Group12_Data_Science_Report.pdf) · [Edit or rebuild the report](report/README.md) · [Results](results/README.md)

We use the titles, abstracts and reference lists of 130,855 papers from eight machine learning venues. We follow citations to identify influential work, suggest references for a draft and choose papers for a reading list.

| Task | Output | Evaluation |
| --- | --- | --- |
| [Influence ranking](docs/foundation.md) | Rankings across all eligible papers, among peers and after five years | Test-of-Time winners, Best Paper awards and presentation types |
| [Citation recommendation](docs/drafts.md) | References for a draft based on its text and the bibliographies of similar papers | Retrieval recall and ranking of withheld references |
| [Topic search](docs/topics.md) | A reading list for a search phrase | Coverage of subtopics in published surveys |

![The same network of five papers gives three rankings using citation counts, references from a similar paper, and a topic query.](report/figures/overview.svg)

In this example A and B each receive two citations. To recommend references for E, we hide its links and use D as the closest text match. D cites B and C. The topic search adds citation importance to text relevance and ranks A and C first.

## Run all three tasks offline

Use Python 3.11 or 3.12. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux or macOS.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m citations demo
```

The demo builds a temporary collection of 50 core papers, one outside paper and 283 links. It runs influence ranking with TF-IDF, the draft anchor baseline and topic search with hashed vectors. These small examples exercise the code without downloading the pretrained models. Use `python -m citations --help` to see the commands.

## Use the study data

Place the UTF-8 JSON Lines files from the [course corpus](https://drive.google.com/drive/folders/1hDcG4jAChkscWkhMF1wYydfyqDfPlSCt) in `data/raw/`. Access depends on the folder's sharing settings. Leave the files unchanged to reproduce the SHA-256 checks.

| File | Contents |
| --- | --- |
| `papers_final.jsonl` | 130,855 core papers with a unique `paperId`, title, year and optional abstract |
| `references_final.jsonl` | One row per core ID, with a `references` array of cited IDs |
| `outside_papers.jsonl` | Metadata for 277,741 outside papers used in the influence and draft studies |

```sh
python -m citations audit --check
python -m scripts.example
python -m scripts.citation_matrices
python -m scripts.check_snapshot --check
```

The first command compares all three files with [the release manifest](results/corpus.json). For a different release or just the two core files, use `python -m citations audit`. The other commands list the links in the Transformer example, count citations by year and venue, and check the two graph baselines through 2025. Each command prints JSON.

## Run a study

- **Influence ranking** uses SPECTER. Install `python -m pip install -r requirements-encoders.txt`, then run `python -m citations foundation` and `python -m scripts.eval_f3_ground_truth`. The [ranking guide](docs/foundation.md) describes the three scores and the citation audit.
- **Citation recommendation** starts with `python -m citations draft prepare` and `python -m citations draft index`. The [draft guide](docs/drafts.md) covers predictions, training from the released pairs, and rebuilding the dataset.
- **Topic search** requires `python -m pip install -r requirements-encoders.txt`. Build an index with `python -m citations topic-index data/raw artifacts/e6/index` and run `python -m citations topic artifacts/e6/index --topic "Attention Transformer"`.

Full runs can take substantial time and memory. The [result records](results/README.md), report and demonstration are usable without the large data files. The [command line](citations/) connects the [influence ranking](f3/), [draft recommender](f4/) and [topic search](e6/) modules. Generated datasets, indexes, fitted models and logs stay under `artifacts/` and are ignored by Git.
