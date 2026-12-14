# Evaluation records

These files come from the graph study. Row counts describe the supplied files before joining to a snapshot or applying eligibility rules.

| File | Records | Use |
| --- | ---: | --- |
| [f3_tot_awards.csv](f3_tot_awards.csv) | 47 | Test-of-Time awards. The 2025 global comparison uses 46 eligible winners. |
| [f3_best_papers.csv](f3_best_papers.csv) | 123 | Best or Outstanding Paper awards for within-year comparisons |
| [f3_oral_vs_poster.csv](f3_oral_vs_poster.csv) | 12,979 | Presentation categories for comparisons within venue and year |
| [f1_edge_audit_gold.csv](f1_edge_audit_gold.csv) | 420 | Automatic diagnostics on citation roles |
| [f5_multihop_qa_150.json](f5_multihop_qa_150.json) | 150 | Optional multi-hop questions for the graph extension |

The award and presentation files include paper identifiers and source information. These distinctions are proxies for impact and selection by a committee. See [the evaluation script](../../scripts/eval_f3_ground_truth.py) for the filters and confidence intervals.

The edge file records an older paper in `src_old` and a later paper in `dst_new`. Codes 0, 1 and 2 denote background, comparison and core extension. The notes identify an automated dual audit. The two annotator columns cannot establish agreement between independent human readers.
