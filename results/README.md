# Results

[Report](../output/pdf/Group12_Data_Science_Report.pdf) · [Figure source](../report/figures.py) · [Project guide](../README.md)

## Corpus and graph statistics

| File | Recreate from the repository root | Contents |
| --- | --- | --- |
| [corpus.json](corpus.json) | `python -m citations audit --check` | Exact hashes of the three input files, record counts, link coverage and yearly totals |
| [attention.json](attention.json) | `python -m scripts.example` | Links among the top 15 papers for the example query and annual incoming links to the original Transformer paper |
| [citation_matrices.json](citation_matrices.json) | `python -m scripts.citation_matrices` | Counts by publication year and venue. Rows identify citing papers and columns identify cited papers. |
| [snapshot_check.json](snapshot_check.json) | `python -m scripts.check_snapshot --check` | Graph sizes, eligibility and award counts for PageRank and direct citations through 2025 |

The cohort comparison divides each column of the year matrix by the number of papers published that year. It accumulates citations starting in the following year, stopping after five years or at the end of 2025.

## Influence ranking

The [ranking guide](../docs/foundation.md) lists the commands for generating scores and evaluating them. The [snapshot check](snapshot_check.json) uses all three raw files. It counts each matched citation once, applies the observation date and ranks eligible core papers, breaking ties by ascending paper ID.

| Files | What they measure |
| --- | --- |
| [Award and presentation tests](foundation/gold_eval_results.json) | Each ranking uses the same pool within a comparison. The main presentation test averages the AUCs for conference and year groups, weighting by the number of papers in each group. |
| [Paired comparisons](foundation/gold_paired.csv) · [All presentation records](foundation/itt_auc.csv) · [Paired differences with all records](foundation/itt_delta.csv) | The paired presentation tests weight each talk–poster pair equally within the collection of valid pairs. In the all-records test, papers without a combined score rank last. |
| [Audit](foundation/audit_results.json) | Counts, rates and uncertainty for 210 labelled citations. Recalculate from the [sample and key](../data/ground_truth/README.md#citation-audit). |
| [Topics](foundation/f3_clusters.csv) · [Eligible counts by year and topic](foundation/cohort_sizes.csv) · [Stability](foundation/cluster_stability_ari.json) · [Group count comparison](foundation/k_sensitivity.json) | The first two files describe the final 20 groups. The sensitivity test fits new groups at each value of k, so its counts can differ from the final assignments. |
| [Distributions](foundation/table_metrics.csv) · [Component correlations](foundation/table_spearman.csv) · [Baseline correlations](foundation/table_f3_vs_baseline_spearman.csv) | Summary statistics and rank correlations for the measures in the influence study. |
| [First ten by score](foundation/table_top10.csv) · [First three per topic](foundation/table_top3_per_cluster.csv) | Example rankings excluding likely surveys. The award tests include eligible surveys. |

## Study files

[studies.json](studies.json) contains the settings, citation evidence counts and recommendation results. [figure_data.json](figure_data.json) supplies draft ranking scores by list length and survey hits by citation count. [draft_export.json](draft_export.json) contains split statistics, the model revision and file hashes for the released pairs.

| Task | Experiment record | Scope |
| --- | --- | --- |
| F3 | [Influence study](https://github.com/VietDangH/IntroDS/tree/365d60bc2cbb76161e54e8ae7ac8bb34c086b689/F3/f3_final) | Rankings through 2025, five-year follow-up, topic assignments and citation evidence |
| F4 | [Executed ranking notebook at 14db13a](https://github.com/VietDangH/IntroDS/blob/14db13a58b054fefe43729427b4d7c2bc3468db3/citation_predict_EXPERIMENT.ipynb) and [pair export](https://drive.google.com/drive/folders/16f-FRGc8Qe_lhtGhLJnLC6O16pmBZ2Ty) | Candidate recall uses all test drafts. The reranking table uses test queries with a retrieved positive. |
| E6 | [Survey study at 388f2f3](https://github.com/VietDangH/IntroDS/blob/388f2f36761224237ea6b26005f9f9d36e88fa15/final_report.md) with [comparison files](https://github.com/VietDangH/IntroDS/tree/3b1d9ab02f7f40e3a21ef8b4c38cd0c17e3046d4/archived) and [study protocol](../docs/topic-study.md) | Locked ranking settings, two survey panels and the overlap-reduced comparison |

In the draft experiment, LambdaMART alone scored 0.3603 NDCG@10. Combining it with anchor support raised the score to 0.4039. Diversifying the top ten produced the final score of 0.4041.
