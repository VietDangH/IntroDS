# Draft citation ranking

[Repository](../README.md) · [Draft example](../examples/draft.json) · [Training notebook](../notebooks/draft_ranking.ipynb) · [Export manifest](../results/draft_export.json)

## Recommend papers for a draft

Start in the repository root with the three raw files and the base environment. Choose a fresh output directory for each preparation, index and draft. Use the default paths for this first run.

```sh
python -m citations draft prepare
python -m citations draft index
python -m citations draft candidates --draft examples/draft.json
python -m citations draft rank artifacts/f4/draft/candidate_features.csv -k 10
```

A draft needs an ID, year and text. The year determines which papers and links are visible. The draft's own links in both directions are hidden. The index is fitted on training years. Candidate retrieval combines lexical and latent text matches with a walk over the visible citation graph. The baseline score counts support from similar papers' bibliographies. Output IDs can be joined to `paper_id` in `artifacts/f4/prepared/papers.jsonl`.

For a small run, add `--limit-main 600 --limit-outside 900 --svd-dim 32` to `prepare`. The sample is for checking the code only. To keep it separate from a full run, set `--out` explicitly and pass the resulting `--prepared` and `--index` paths to later commands.

## Train and use the hybrid model

1. Get the [draft citation dataset](https://drive.google.com/drive/folders/16f-FRGc8Qe_lhtGhLJnLC6O16pmBZ2Ty) or rebuild it as described below. The release comprises 11 files, about 13.1 GB. Put the contents directly in `artifacts/f4/dataset_dense/` or set `F4_DATASET_DIR` to their folder.
2. Install `requirements-notebooks.txt` with pip, run `python -m jupyter lab` and execute [draft_ranking.ipynb](../notebooks/draft_ranking.ipynb) in order. It uses the train, val and test pair CSVs. Allow space for Parquet copies and memory for 27.2 million pairs. The trained LightGBM model and metrics go to `artifacts/f4/experiment/`.
3. Build the full preparation and index as above. Install the encoder requirements and score a draft with the fitted model.

```sh
python -m pip install -r requirements-encoders.txt
python -m citations draft candidates --draft examples/draft.json --enrich --out artifacts/f4/enriched
python -m citations draft rank artifacts/f4/enriched/candidate_features.csv --model artifacts/f4/experiment/lgbm_f4_best.txt --alpha 0.25 -k 10
```

The study used sparse retrieval followed by three BGE cosine features. The `--enrich` option encodes the draft and its retrieved papers, leaving retrieval and anchors fixed. Use `--device cuda` with a compatible GPU. The optional `embed` and `--embeddings` route changes retrieval and belongs to a separate experiment.

[The shared scoring code](../f4/rerank.py) constructs 24 features from 16 measured and eight derived columns. The selected blend assigns 0.25 to the normalized LambdaMART score and 0.75 to normalized log anchor support. Use the validation-selected weight if retraining changes the optimum. Greedy diversification adjusts the first ten positions. Each result displays the score before this adjustment as `base_score`.

## Regenerate training pairs

With a fresh full preparation and index, run the following commands. This route can take considerably longer than downloading the release.

```sh
python -m citations draft dataset
python -m citations draft dense-features --device cpu
```

Use `dataset --resume` after interruption with matching settings. To test a small export, pass `--max-queries 3` for three queries per split. The dense step supports CUDA and checkpoints. It fills the full-text, problem-to-method and method-to-method cosine columns and checks that other cells are unchanged.

Training goes through 2021, validation covers 2022–23, and testing starts in 2024. Only training receives injected positives or sampled negatives. Candidate recall compares the retrieved list with all eligible references in `queries.jsonl`. The notebook evaluates ordering on queries with at least one positive candidate, 48,004 of 48,329 test drafts. Its recall denominator is the number of positives in the candidate set. The report keeps the two measurements separate.
