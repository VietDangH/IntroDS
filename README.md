# Ranking Scientific Papers

**Group 12 · Introduction to Data Science · Semester 20261**

[Read the report](output/pdf/Group12_Data_Science_Report.pdf) · [Edit or rebuild the report](report/README.md) · [Trace the results](results/README.md)

A citation connects a paper to earlier work. We use the same relation to answer three questions, with a different set of visible papers and links in each case.

| Question | What the system returns | How we check it |
| --- | --- | --- |
| [Which papers shaped a field?](docs/foundation.md) | A historical ranking, a cohort ranking and a fixed-window ranking | Test-of-Time awards, Best Papers and presentation categories |
| [What should a draft cite?](docs/drafts.md) | A shortlist based on similar papers and their bibliographies | Retrieval coverage and ranking of withheld references |
| [Where should I start reading?](docs/topics.md) | A topic reading list with optional groups | Coverage of distinct directions in published surveys |

![Two panels show references within the top 15 and the yearly citations of the Transformer paper.](report/figures/attention.svg)

In the saved *Attention Transformer* example, the paper at rank 11 was cited by every other paper in the list. The left panel shows those 14 links in orange. The right panel uses the full set of core papers. The last year is incomplete.

## Run all three tasks offline

Use Python 3.11 or 3.12. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux or macOS.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m citations demo
```

The demo builds 50 synthetic papers and 283 links in a temporary directory. It runs graph scoring, the draft anchor baseline and topic search. It uses hashed vectors in place of MiniLM so the demonstration needs no model downloads. The returned IDs test the workflow only. Use `python -m citations --help` to see the commands.

## Use the study data

Place the UTF-8 JSON Lines files from the [course corpus](https://drive.google.com/drive/folders/1hDcG4jAChkscWkhMF1wYydfyqDfPlSCt) in `data/raw/`. Access depends on the folder's sharing settings. Leave the files unchanged to reproduce the SHA-256 checks.

| File | Contents |
| --- | --- |
| `papers_final.jsonl` | 130,855 core papers with a unique `paperId`, title, year and optional abstract |
| `references_final.jsonl` | One row per core ID, with a `references` array of cited IDs |
| `outside_papers.jsonl` | Metadata for 277,741 external targets, used by the full draft study |

```sh
python -m citations audit --check
python -m scripts.example
python -m scripts.check_snapshot
```

The first command compares all three files with [the release manifest](results/corpus.json). For a different release or just the two core files, use `python -m citations audit`. The other commands reconstruct the links in Figure 1 and check the two graph baselines through 2025. All three print JSON.

## Run a study

- **Foundational ranking** uses `python -m citations foundation` and then `python -m scripts.eval_f3_ground_truth`. The graph team's earlier export contained 130,694 core papers. The baseline check above quantifies the effect of using the newer release.
- **Draft citation ranking** starts with `python -m citations draft prepare` and `python -m citations draft index`. The [draft guide](docs/drafts.md) covers predictions, training from the released pairs, and rebuilding the dataset.
- **Topic reading lists** require `python -m pip install -r requirements-encoders.txt`. Build an index with `python -m citations topic-index data/raw artifacts/e6/index` and run `python -m citations topic artifacts/e6/index --topic "Attention Transformer"`.

Full runs can take substantial time and memory. The [result records](results/README.md), report and demonstration are usable without the large data files. The shared entry point lives in [citations](citations/). The original task IDs remain in [f3](f3/), [f4](f4/) and [e6](e6/) so the code can be traced to each team's work. Generated datasets, indexes, fitted models and logs stay under `artifacts/` and are ignored by Git.
