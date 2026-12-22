# Topic reading lists

[Repository](../README.md) · [Study results](../data/results/studies.json) · [Colab notebook](topics_colab.ipynb)

## Build and query

Put the two core files in `data/raw/`. The topic index uses the entire core, including the partial 2026 records. It ignores outside targets when counting citations.

```sh
python -m pip install -r requirements-encoders.txt
python -m citations topic-index data/raw artifacts/e6/index --batch-size 128
python -m citations topic artifacts/e6/index --topic "Attention Transformer" -k 15
```

Use a new destination for each build. To use a GPU, append `--device cuda` to `topic-index`. The first encoder call downloads the MiniLM revision specified in [index.py](index.py). A local model can instead be placed at `mini/<revision>/`. The [Colab notebook](topics_colab.ipynb) takes a copy of the repository from your Drive.

The index contains a SQLite term index, row-aligned unit vectors and incoming counts. The reader verifies their hashes against the manifest. The query combines BM25 and cosine ranks, keeps 750 candidates, and adds scaled log incoming counts to normalized retrieval scores. Results expose the initial rank, final rank and both score components.

## Score a linked survey

```sh
python -m citations topic-eval task3_reading_lists/example_survey.jsonl -k 15
```

Each line contains a unique `query_id`, its survey `family`, a candidate `pool`, a `ranked` list drawn from the pool, and `paths` mapping eligible reference IDs to all their survey directions. Include eligible references even when they were missed. The [example](example_survey.jsonl) has two papers and two directions. Assigning the flexible paper to B leaves A available for the second paper, so both can count.

The scorer finds a maximum matching between distinct papers and directions. It also reports hits, recall, breadth and pool recall. It averages linked queries within a family, then averages families equally. The bundled example tests the metric. The original linked survey files and saved model index are external to this repository. See the [data guide](../data/README.md) for the survey releases.

## Survey families and split

For two sets $A,B$, use $J(A,B)=|A\cap B|/\max(1,|A\cup B|)$. Within each release, connect queries when Jaccard similarity is at least 0.50 for query token sets or 0.35 for mapped reference ID sets. For this step alone, remove the generic query terms `in on an a for the with and of to from via using through at survey comprehensive overview review`. The connected components define families.

In TaxoBench-CS, also link arXiv IDs `2408.08632` and `2411.15296`. Assign their family to development, along with families containing a survey whose title matches the case-insensitive pattern `graph neural|graph convolut|\bgnns?\b|position(al)? (encod|embed)`. For each remaining family, hash the string `rec20261213-` followed by its lexicographically smallest survey ID with SHA-256. Interpret the first eight hexadecimal digits as an integer. A remainder of zero modulo three assigns the family to development. The rest enter test.
