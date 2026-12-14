# Evidence behind the report

[Report](../output/pdf/Group12_Data_Science_Report.pdf) · [Figure source](../report/figures.py) · [Project guide](../README.md)

## Checks on the shared release

| File | Recreate from the repository root | What it establishes |
| --- | --- | --- |
| [corpus.json](corpus.json) | `python -m citations audit --check` | Exact hashes of the three input files, record counts, link coverage and yearly totals |
| [attention.json](attention.json) | `python -m scripts.example` | Links between the saved 15 topic IDs and annual incoming links to the original Transformer paper |
| [snapshot_check.json](snapshot_check.json) | `python -m scripts.check_snapshot` | Independent 2025 PageRank and indegree baselines on the unmerged core |

The first two commands use the full shared collection. The third retains core endpoints through 2025, scores the whole snapshot, then filters for an age of at least two years and five incoming links. It breaks score ties by ascending ID.

## Team experiments

[studies.json](studies.json) transcribes selected results from the runs below. Its arrays provide the numerical inputs to the comparison figures. Missing cells are left null. [draft_export.json](draft_export.json) retains the split statistics, model revision and file hashes from the released pair manifest. Machine-specific paths were omitted.

| Task | Source preserved in Git history | Scope |
| --- | --- | --- |
| F3 | [Graph report at 68a0d4a](https://github.com/VietDangH/IntroDS/blob/68a0d4a8f7f908fd3c2dac79629d26a1a89727b6/report/F3.tex) | Earlier core export, cleaned graph and strict 2025 comparison cohorts |
| F4 | [Executed ranking notebook at 14db13a](https://github.com/VietDangH/IntroDS/blob/14db13a58b054fefe43729427b4d7c2bc3468db3/citation_predict_EXPERIMENT.ipynb) and [pair export](https://drive.google.com/drive/folders/16f-FRGc8Qe_lhtGhLJnLC6O16pmBZ2Ty) | Candidate recall uses all test drafts. The reranking table uses test queries with a retrieved positive. |
| E6 | [Survey study at 388f2f3](https://github.com/VietDangH/IntroDS/blob/388f2f36761224237ea6b26005f9f9d36e88fa15/final_report.md) and [local study record](../docs/topic-study.md) | Locked ranking settings, two survey panels and the overlap-reduced comparison |

For F4 the saved notebook distinguishes LambdaMART alone (0.3603 NDCG@10), the validation-selected blend (0.4039), and the final diversified list (0.4041). We use these stage-specific scores throughout. The graph check and running example can be recomputed independently of training. They do not regenerate the original model comparisons.
