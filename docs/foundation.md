# Ranking papers by influence

[Project guide](../README.md) · [Settings](../f3/config.py) · [Labels](../data/ground_truth/README.md) · [Results](../results/foundation/)

## Build the rankings

Run these commands from the repository root with [all three corpus files](../README.md#use-the-study-data) in `data/raw/`.

```sh
python -m pip install -r requirements-encoders.txt
python -m citations audit --check
python -m scripts.check_snapshot --check
python -m citations foundation
```

The snapshot check needs only the base requirements. It builds the citation graph, checks the number of papers and links at each step, then compares the citation count and PageRank results with [the published counts](../results/snapshot_check.json).

The last command downloads `allenai-specter` on first use. Encoding the titles and abstracts is the most expensive step. Use `--st_model PATH` for a local model or reduce `--batch_size` if memory is limited. To try the workflow offline, run `python -m citations demo`. For a separate text baseline on the course data, run `python -m citations foundation --embed_backend tfidf --out_dir artifacts/f3-tfidf`. Changing the text representation changes the topics, citation evidence and combined rankings.

## Read the scores

The graph includes references to outside papers. Only core papers can enter the rankings. We exclude citations with a known endpoint after 2025. To trace influence forward, we reverse the links and remove those with unknown dates, inconsistent dates or cycles within a year. Topic assignments use the available collection, including later papers, so the comparison is retrospective.

In `artifacts/f3/f3_scores.csv`, select rows with `status=eligible` for the first two comparisons. Use `window_eligible` for the third. Larger scores rank higher. A missing score indicates that the paper did not qualify.

| Column | What the score measures | Papers |
| --- | --- | ---: |
| `S_seminal` | Influence through 2025 among papers at least two years old with five or more citations. Half the score comes from four measures of network position. The other half comes from breadth, duration and reach through strong links. | 43,484 |
| `S_seminal_cohort` | The same seven measures relative to papers from the same year and topic. Groups smaller than 30 use the publication year alone. | 43,484 |
| `S_window` | Influence in the five years after publication. A paper needs a complete five years and at least five citations in that period. | 21,972 |

The run saves topic names in `f3_clusters.csv`, assignments in `cluster_assignments.csv` and the fitted groups and reduced vectors in `cluster_state.npz`. To reuse the assignments, pass `--cluster_state artifacts/f3/cluster_state.npz`. You can edit `final_name` in the adjacent CSV or supply another matching file with `--cluster_names`. To try a different number of groups, use `--recluster_from artifacts/f3/cluster_state.npz --k 40 --out_dir artifacts/f3-k40`.

## Evaluate the rankings

```sh
python -m scripts.eval_f3_ground_truth
python -m scripts.eval_f3_paired
python -m scripts.eval_f3_itt
python -m scripts.analyze_f3_clusters
python -m scripts.export_f3_tables
```

The first command writes `artifacts/f3/gold_eval/gold_eval_results.json`. We use the same eligible papers for each method in a comparison. A paper can have both a presentation record and an award. The optional `--dedup` flag removes overlaps across these tests.

The paired comparison resamples the same observations for each ranking. The next test includes papers below the citation threshold. The last two commands check sensitivity to the number and initialization of topic groups and export the summary tables. See [how to read the results](../results/README.md#influence-ranking) for the weighting used in each test.

## Check the citation labels

Run `python -m scripts.eval_f3_edge_audit` with the base environment to score the 210 [included pairs](../data/ground_truth/README.md). The command needs neither the corpus nor a model download. Use `--out-json artifacts/f3/audit_results.json` to save the results after creating the output directory. The unlabelled sample and key written by a new ranking run belong together. Join each sample to its own key by `edge_id`.
