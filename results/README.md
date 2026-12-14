# Results

[Report](../output/pdf/Group12_Data_Science_Report.pdf) · [Figure source](../report/figures.py) · [Project guide](../README.md)

## Corpus and graph statistics

| File | Recreate from the repository root | Contents |
| --- | --- | --- |
| [corpus.json](corpus.json) | `python -m citations audit --check` | Exact hashes of the three input files, record counts, link coverage and yearly totals |
| [attention.json](attention.json) | `python -m scripts.example` | Links among the top 15 papers for the example query and annual incoming links to the original Transformer paper |
| [citation_matrices.json](citation_matrices.json) | `python -m scripts.citation_matrices` | Counts by publication year and venue. Rows identify citing papers and columns identify cited papers. |
| [snapshot_check.json](snapshot_check.json) | `python -m scripts.check_snapshot` | 2025 PageRank and indegree baselines before deduplication |

The cohort comparison divides each column of the year matrix by the number of papers published that year. It accumulates citations starting in the following year, stopping after five years or at the end of 2025.

The snapshot check retains core endpoints through 2025, scores the whole snapshot, then filters for an age of at least two years and five incoming links. It breaks score ties by ascending ID.

## Ranking experiments

[studies.json](studies.json) contains the model comparisons. [figure_data.json](figure_data.json) adds the correlations among the eight influence measures, bootstrap intervals for award percentiles, draft ranking scores at 10, 20 and 50 positions, and survey hits by citation count. Missing cells are left null. [draft_export.json](draft_export.json) retains the split statistics, model revision and file hashes from the released pair manifest. Use these hashes to check the downloaded pair files.

| Task | Experiment record | Scope |
| --- | --- | --- |
| F3 | [Graph report at 68a0d4a](https://github.com/VietDangH/IntroDS/blob/68a0d4a8f7f908fd3c2dac79629d26a1a89727b6/report/F3.tex) | Historical graph snapshot and strict 2025 comparison cohorts |
| F4 | [Executed ranking notebook at 14db13a](https://github.com/VietDangH/IntroDS/blob/14db13a58b054fefe43729427b4d7c2bc3468db3/citation_predict_EXPERIMENT.ipynb) and [pair export](https://drive.google.com/drive/folders/16f-FRGc8Qe_lhtGhLJnLC6O16pmBZ2Ty) | Candidate recall uses all test drafts. The reranking table uses test queries with a retrieved positive. |
| E6 | [Survey study at 388f2f3](https://github.com/VietDangH/IntroDS/blob/388f2f36761224237ea6b26005f9f9d36e88fa15/final_report.md) and [local study record](../docs/topic-study.md) | Locked ranking settings, two survey panels and the overlap-reduced comparison |

In the draft experiment, LambdaMART alone scored 0.3603 NDCG@10. Combining it with anchor support raised the score to 0.4039. Diversifying the top ten produced the final score of 0.4041.
