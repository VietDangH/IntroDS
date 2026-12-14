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

## Compare releases

The earlier graph export had 3,287 JMLR papers. The shared files have 3,448. Run `python -m scripts.check_snapshot` to score indegree and PageRank before near-duplicate merging on the newer core. Its [record](../results/snapshot_check.json) gives 43,484 eligible papers. The graph team's original analysis had 43,408. The two top-500 award counts agree across the two runs.

## Optional analyses

Use `--stage f0`, `--stage f1` or `--stage f3` to rerun one stage after its inputs exist. The [graph notebook](../notebooks/graph_extensions.ipynb) compares k-core variants and examines edge features. Install `requirements-notebooks.txt` for these analyses.

The graph team's lineage, draft baseline and multi-hop QA studies remain available through `--stage all`. The draft baseline in this directory is a separate experiment from the submitted [draft ranker](drafts.md). Multi-hop QA uses local extractive answers by default. Its optional remote mode sends the question and paper excerpts to an external model and can incur charges. It requires the openai Python package, an API key and explicit opt-in through the f5.allow_remote setting.

The optional label collection scripts in [scripts](../scripts/) may contact external sources or regenerate files. They are unnecessary for evaluation with the included labels.
