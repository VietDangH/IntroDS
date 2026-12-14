# Foundational paper ranking

[Repository](../README.md) · [Configuration](../configs/config.yaml) · [Evaluation files](../data/ground_truth/README.md)

Use the two core files under `data/raw/` and the base Python environment. Run from the repository root.

```sh
python -m citations foundation
python -m scripts.eval_f3_ground_truth
```

1. **F0** normalizes metadata, reconciles duplicates, fits a TF-IDF/SVD text representation and builds two directed graphs. Citations point from newer work to its references. The flow graph reverses the direction and removes chronologically inconsistent edges and same-year cycles.
2. **F1** computes publication and edge features. Cross-fitted predictions weight evidence of influence along flow edges. The edge audit contains automatic labels. Use it as a diagnostic.
3. **F3** computes authority and evidence of later uptake at the configured observation years. The 2025 ranking requires a paper to be at least two years old and to have at least five incoming citations. Cohort and five-year scores use their own comparison sets. The graph cutoff does not refit all earlier text and edge models. Interpret the results retrospectively.

The default run writes `artifacts/f3/processed/f3_scores_2025.parquet` plus the 2021 and 2023 snapshots. Use `S_seminal_strict` for eligible global scores. Other columns support downstream experiments and can contain fallback scores for ineligible papers. The second command writes the report's evaluation format to `artifacts/f3/gold_eval/gold_eval_summary.md` and `gold_eval_results.json`. The internal pipeline summary also contains development diagnostics with different denominators.

## Snapshot and eligibility

The 2025 snapshot in the report contains 111,844 papers after deduplication. Of these, 43,408 meet the global eligibility criteria. The [baseline check](../results/snapshot_check.json) uses the current core files before deduplication. Run `python -m scripts.check_snapshot` to inspect the resulting population and the top-100 and top-500 counts for PageRank and indegree.

## Optional analyses

Use `--stage f0`, `--stage f1` or `--stage f3` to rerun one stage after its inputs exist. The [graph notebook](../notebooks/graph_extensions.ipynb) compares k-core variants and examines edge features. Install `requirements-notebooks.txt` for these analyses.

Run the optional lineage, draft baseline and multi-hop QA analyses with `--stage all`. For the full citation recommendation experiment, use the [draft ranker](drafts.md). Multi-hop QA uses local extractive answers by default. Its optional remote mode sends the question and paper excerpts to an external model and can incur charges. It requires the openai Python package, an API key and explicit opt-in through the f5.allow_remote setting.

The optional label collection scripts in [scripts](../scripts/) may contact external sources or regenerate files. They are unnecessary for evaluation with the included labels.
