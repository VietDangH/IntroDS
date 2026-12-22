# Evaluation labels for influence ranking

The first three files link paper identifiers to conference decisions. Their row counts precede the age and citation filters in the [ranking guide](../../task1_influence/README.md).

| File | Rows | What we test |
| --- | ---: | --- |
| [f3_tot_awards.csv](f3_tot_awards.csv) | 47 | How many Test-of-Time winners appear in the first 100 or 500 places? Of the 47 winners, 46 qualify. |
| [f3_best_papers.csv](f3_best_papers.csv) | 123 | Where do papers with awards or honorable mentions rank among their peers? Of these, 119 qualify. |
| [f3_oral_vs_poster.csv](f3_oral_vs_poster.csv) | 12,979 | Does a talk, spotlight or highlight rank above a poster at the same conference in the same year? The main comparison includes 10,062 papers. |

## Citation audit

The [sample](edge_audit_sample_filled.csv) contains 210 pairs of titles and abstract excerpts. A language model assigned one label per pair without seeing the group or scores. The labels describe use, extension, comparison, background or uncertainty. They refer to the evidence in the excerpts.

The [key](edge_audit_key.csv) links each `edge_id` to a group and three signals. The signals measure text similarity, shared references and reuse of terms. Each group has 70 pairs. Two weak pairs have uncertain labels, leaving 68 in that group for the comparison of use or extension. Run `python -m task1_influence.evaluation.eval_f3_edge_audit` from the repository root to recalculate the rates, confidence intervals and tests.
