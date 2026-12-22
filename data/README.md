# Data collection and release

[Project](../README.md) · [Report, Chapter 3](../docs/Group12_Data_Science_Report.pdf) · [Corpus counts and SHA-256 hashes](results/corpus.json)

## Sources

Publication lists came from Paper Copilot (106,296 records), DBLP (18,159), the Journal of Machine Learning Research (3,448) and the Computer Vision Foundation (2,952). They span seven conferences and one journal from 2010 to 2026. Coverage for 2026 is incomplete.

The group matched identifiers to Semantic Scholar and OpenAlex for abstracts and reference lists, and obtained 16 additional abstracts from arXiv. Each bibliography counts a cited ID once and excludes self-links. The release contains 5,519,091 links, including 2,474,686 between core papers. Outside papers have metadata when at least two core papers cite them.

## Get the corpus

Download the [course release](https://drive.google.com/drive/folders/1hDcG4jAChkscWkhMF1wYydfyqDfPlSCt) into `data/raw/`. Drive access depends on the folder permissions. Keep the original UTF-8 JSON Lines files unchanged.

| File | Records | Contents |
| --- | ---: | --- |
| `papers_final.jsonl` | 130,855 | Core paper ID, title, publication year, venue and available abstract |
| `references_final.jsonl` | 130,855 | One row per core paper with a list of cited IDs |
| `outside_papers.jsonl` | 277,741 | Outside metadata for Tasks 1 and 2 |

The [collection utilities](collection/) start from the release. The original web crawlers are unavailable here. From the repository root, run the following commands to check the files and reproduce the citation summaries.

```sh
python -m citations audit --check
python -m data.collection.citation_matrices
python -m data.collection.example
```

Use `python -m citations audit` for the two core files alone. The matrix rows denote citing years or venues and the columns denote cited years or venues. The example traces links among the 15 papers in the report’s Transformer reading list.

## Inputs by task

- [Task 1](../task1_influence/) uses all three files and [award, presentation and citation labels](ground_truth/). Only eligible core papers can receive ranks.
- [Task 2](../task2_references/) cleans and merges paper versions before constructing dated indexes. Its [training pair release](https://drive.google.com/drive/folders/16f-FRGc8Qe_lhtGhLJnLC6O16pmBZ2Ty) is separate from the raw corpus.
- [Task 3](../task3_reading_lists/) uses only the first two files for ranking. Evaluation uses [TaxoBench-CS, revision 8d7da21](https://github.com/zhukun1020/TaxoBench-CS/blob/8d7da21d6476ab6a58b01c17aa6c31138e928bac/data/ground_new.zip) and [TaxoBench, revision a4efcca](https://github.com/KongLongGeFDU/TaxoBench/blob/a4efcca98254db6d276327f391825c84027ba9f7/dataset/data.jsonl).
