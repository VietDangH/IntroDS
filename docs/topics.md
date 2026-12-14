# Topic reading lists

[Repository](../README.md) · [Study protocol and comparisons](topic-study.md) · [Colab notebook](../notebooks/topics_colab.ipynb)

## Build and query

Put the two core files in `data/raw/`. The topic index uses the entire core, including the partial 2026 records. It ignores outside targets when counting citations.

```sh
python -m pip install -r requirements-encoders.txt
python -m citations topic-index data/raw artifacts/e6/index --batch-size 128
python -m citations topic artifacts/e6/index --topic "Attention Transformer" -k 15 --group
```

Use a new destination for each build. To use a GPU, append `--device cuda` to `topic-index`. The first encoder call downloads the MiniLM revision specified in [index.py](../e6/index.py). A local model can instead be placed at `mini/<revision>/`. The [Colab notebook](../notebooks/topics_colab.ipynb) takes a copy of the repository from your Drive.

The index contains a SQLite term index, row-aligned unit vectors and incoming counts. The reader verifies their hashes against the manifest. The query combines BM25 and cosine ranks, keeps 750 candidates, and adds scaled log incoming counts to normalized retrieval scores. Results expose the initial rank, final rank and both score components. Optional groups are computed after selection.

## Verify the study example

```sh
python -m citations topic-check artifacts/e6/index
```

This is an exact regression check against the saved 130,855-paper study index. It tests the 15 ranked IDs and the initial rank of the Transformer paper. Use the original index if available. Rebuilding with different numerical precision can change close ranks. A small demonstration index cannot pass this check.

## Score a linked survey

```sh
python -m citations topic-eval examples/survey.jsonl -k 15
```

Each line contains a unique `query_id`, its survey `family`, a candidate `pool`, a `ranked` list drawn from the pool, and `paths` mapping eligible reference IDs to all their survey directions. Include eligible references even when they were missed. The [example](../examples/survey.jsonl) has two papers and two directions. Assigning the flexible paper to B leaves A available for the second paper, so both can count.

The scorer finds a maximum matching between distinct papers and directions. It also reports hits, recall, breadth and pool recall. It averages linked queries within a family, then averages families equally. The bundled example tests the metric. The original linked survey files and saved model index are external to this repository. See the [study record](topic-study.md) for matching rules, paired intervals, overlap controls and the development history.
