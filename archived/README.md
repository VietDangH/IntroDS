# Topic-conditioned literature discovery

Enter a topic to produce a self-contained HTML reading map and a JSON record of how the papers were selected. A paper may support several directions or remain unassigned. The search uses frozen SPECTER2 adapters, BM25 and the paired search rule from `methodological_design/proposed_method.md`. No training or paid API is required.

## Quick start

**Colab** — Open `Run_in_Colab.ipynb` in a fresh runtime. Upload `literature_map.zip` when prompted. By default the notebook reads an 80-paper sample from `MyDrive/s2_data` with Drive mounted read-only. Change `FULL` to `True` for full indexing. Use a GPU for that run. The notebook writes to temporary runtime storage and includes an optional index download.

**Windows** — Run the commands below from the extracted project root with Python 3.11–3.13. The current project workspace already has a local environment and downloaded model files. For a fresh copy, run these setup commands once.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

The following checks use fictional papers and fixed vectors. They only need NumPy and regex.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -v
& $py -m literature_map demo --json artifacts/example.json --html artifacts/example.html
~~~

Open the HTML file in a browser. The expected labels are **Rotary Scaling** and **Relative Bias**. Paper f belongs to both groups. The three gains are 0, +1 and +1. Choose new output names on repeat runs. The CLI refuses to overwrite existing reports.

## Index the corpus once

Point `$data` to the folder containing the current `papers_final.jsonl` and `references_final.jsonl`. Each core paper needs a unique string `paperId`, a title and exactly one reference row with a list of target IDs in `references`. Missing abstracts are allowed. The code preserves available year, conference and source fields. Core-only eligibility comes from the paper table. It reads no outside texts. It preserves the original empty-reference flag and keeps only observed core-to-core edges for display.

~~~powershell
$data = "D:\data\s2_data"
& $py -m literature_map models
& $py -m literature_map prepare --source $data --index artifacts/core --batch-size 8
~~~

- The download command checks the files against metadata from pinned Hugging Face revisions. The base model, proximity adapter and ad hoc query adapter are listed in `literature_map/encoder.py`. Preparation and search load them locally from `.models`. You can pass `--models PATH` consistently to all three commands.
- The model encodes a raw title, separator and abstract into a normalized 768-dimensional vector, keeping up to 512 positions. The manifest records truncation, input hashes, exclusions, preprocessing, revisions and artifact hashes. The full 130,855-row vector matrix alone takes about 383 MiB. Allow further space for SQLite, model weights, caches and temporary files. No full paper-pair matrix is constructed.
- Use `--device cpu` or `--device cuda` to override automatic selection. Reduce the batch size after an out-of-memory error. If encoding stops after `checkpoint.json` appears, add `--resume` to the preparation command. Every 32 batches and at the end it saves progress. It verifies the build configuration and source hashes before resuming. An interruption before the first checkpoint requires a fresh destination. Use a single writer per index.
- For source exclusion in evaluation, create a separate index with `--exclude forbidden_ids.txt`, one exact core ID per line. Supply all known versions. Exclusions happen before computing statistics, edges and vectors. No automatic version inference or title merging is performed. Query filters only restrict eligibility and leave corpus statistics unchanged.

## Run a query

~~~powershell
& $py -m literature_map search "positional embeddings" --index artifacts/core --display 30 --json artifacts/positions.json --html artifacts/positions.html
~~~

Add `--from-year 2018 --to-year 2025` or repeat `--venue` with exact conference names. Years are inclusive. This is a static corpus filter and does not simulate historical availability. Omit `--display` to return all inspected papers. Without `--json`, the record is written to standard output.

### How to read the map

1. The topic screen admits papers by cosine or a full normalized phrase match inside a single field. Reciprocal rank fusion combines positive BM25 and valid semantic ranks. The membership test uses separate lexical evidence.
2. Enriched title bigrams and trigrams propose directions. Two anchors must share at least two token types after removing the topic, label and overly frequent tokens. Each additional member must pass against both anchors. Near-duplicate directions are suppressed. Two visible members make a direction tentative.
3. Each paired turn compares specialized retrieval to the original topic order on the same unseen pool. A paper earns a vote only when it supports the tested direction exclusively. The search for that direction continues only on positive gain. Closing a search leaves the direction eligible for display. Both pages count toward cost, even if the same paper occurs on both.
4. The display reserves both anchors, then takes turns adding supported members and fills remaining space by original rank. Representatives maximize average masked peer similarity among displayed members. Expand a paper for shared terms and provenance. Arrows show observed citations and imply no causal relationship.

The JSON includes `papers`, `directions`, `shared`, `unassigned`, `citations`, `settings`, `warnings` and a separate `trace`. Label and evidence offsets are zero-based, half-open Python character positions into the original title or abstract. The trace includes inspected IDs outside the reader's display, frozen predicates, votes, overlaps, costs and stopping conditions. The validator checks source text, evidence spans, page accounting, assignments and induced edges before export.

### Provisional settings

| Argument | Default | Meaning |
|---|---:|---|
| `--budget` | 200 | Total charged search positions |
| `--initial` | 40 | Initial topic positions |
| `--page` | 10 | Positions per subsequent page |
| `--display` | unlimited | Distinct visible papers |
| `--shortlist` | 48 | Phrase proposals per build |
| `--carriers` | 8 | Candidate anchor papers per phrase |
| `--capacity` | 32 | Maximum registered predicates |
| `--floor` | 0.80 | Minimum semantic cosine for nonliteral matches |
| `--frequency` | 0.25 | Maximum token document-frequency fraction |
| `--peer` | 0.10 | Minimum masked token similarity |
| `--duplicate` | 0.80 | Jaccard threshold for suppressing a direction |

Use `--settings file.json` for a JSON object with these names without dashes. Explicit CLI flags take priority. The fictional settings in `examples/settings.json` are specific to the worked example.

## Reproduce the real-data integration check

~~~powershell
& $py -m literature_map.sample --source $data --output artifacts/sample
& $py -m literature_map prepare --source artifacts/sample --index artifacts/sample-index --batch-size 8
& $py -m literature_map search "graph neural networks" --index artifacts/sample-index --budget 40 --initial 14 --page 4 --display 12 --html artifacts/sample.html --json artifacts/sample.json --notice "Integration check on a topic-enriched 80-paper sample."
~~~

The sampler takes the first 18, 14 and 12 titles matching “graph neural network”, “graph convolution” and “graph representation” respectively, plus 36 other records in file order. It preserves within-sample citations and whether each original list was empty. It drops other metadata beyond ID, title, abstract, year and conference. Use the original two tables for research.

On this deliberately biased sample, a provisional cosine floor of 0.30 admitted every paper. I moved the starting value to 0.80 based on this diagnostic. It has no independent calibration. The smaller initial page allows paired retrieval on the small sample. In the local CPU check 36 papers passed, 36 were inspected and 39 positions were charged. The 12 displayed papers included three in **Combinatorial Optimization**, nine unassigned and six recorded citation edges. The one paired turn had zero gain. The sample cannot establish research quality, generalization or reader benefit. The public-survey evaluation, baselines and full encoding remain separate work.

The pinned adapter library can warn about inactive adapters while resetting state during initial loading. The encoder checks the active adapter before every forward pass. An activation failure stops the run. The model files, real data, indexes and research outputs are excluded from the source ZIP.
