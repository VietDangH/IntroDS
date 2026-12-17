# Research Paper Selection & Citation Graph Framework

A modular framework for query-focused paper set selection, graph retrieval,
communities and bridge discovery. One typed FrameworkConfig owns all pipeline settings; E1-E6 retain their original definitions.
The corrected entry point is **Research_Paper_Set_Selection_Colab (2).ipynb**.

## Run in Google Colab

1. Copy the complete project folder, including `research_roadmap/`, `examples/`,
   and requirements files, to `/content/drive/MyDrive/research_roadmap_project`.
2. Open `Research_Paper_Set_Selection_Colab (2).ipynb` in Colab. Set PROJECT_DIR in section 1 and data/cache paths on CONFIG in section 3. Source stays in actual Python files.
3. Configure optional features in section 3. Defaults preserve the supplied
   notebook: NLP, Top-1500, K=15, importance weights .5/.3/.2, one-year time bins,
   E1-E6 and display-only results. New graph features are off by default.
4. Restart Runtime, then Run All. The resumable builder loads existing embedding
   caches or creates missing ones. No embedded source archive is used.

The notebook uses `Qwen/Qwen3-Embedding-0.6B` at revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, with embedding batch size 8.
Its configuration overrides only these three settings on the historical preset.
Use a Colab GPU for embeddings; FAISS retrieval uses CPU. After updating the
requirements, run section 2, restart the runtime, then run all cells. The model
change creates a separate embedding cache automatically. The historical
`legacy_h1()` preset still uses MiniLM. Change the revision when changing models.
`USE_SAMPLE_DATA=True` selects the supplied 10-paper samples;
`OFFLINE_TEST_EMBEDDINGS=True` additionally uses explicitly synthetic vectors.
They validate software execution only. Output files are optional; keep
`CONFIG.output.directory=None` for display-only queries.

## New capabilities and guides

* [Deliverables guide](docs/REFACTOR_SUMMARY.md): completed configuration refactor, examples, verification and source locations.
* [Algorithm definitions](docs/ALGORITHMS.md): relationship graphs, candidate generation, communities and selection.
* [Configuration and formulas](docs/CONFIGURATION.md): the complete configuration tree, every migration field, defaults, choices and examples.
* [Migration](docs/MIGRATION.md): Drive workflow, compatibility and extension adapters.
* [Changelog](docs/CHANGELOG.md) and [actual test results](docs/TEST_RESULTS.md).
* [Configuration examples](examples/configurations.py) and an independent
  [custom objective](examples/custom_objective.py).

Typed configuration lives in `configuration/`; algorithm modules live in `core/`, `relations/`, `candidates/`, `communities/`,
`scoring/`, and `objectives/`. `ResearchFramework` composes them through the
existing pipeline. Sparse relation layers retain typed weights; expansion,
propagation, importance, bridge measurement and selection have separate scores.
Optional Louvain/betweenness dependencies are in `requirements-graph.txt`.
No F2 notebook or lineage implementation was supplied; the corrected paper
selection notebook is the implemented entry point.

## Files and Python API

| File | Purpose |
|---|---|
| `research_roadmap/data.py` | Streaming inspection, schema mapping, normalization, graph construction |
| `research_roadmap/retrieval.py` | Conservative text cleaning, resumable embeddings, BM25, FAISS, RRF |
| `research_roadmap/graph.py` | Topic-weighted citations, year cohorts, personalized PageRank, availability |
| `research_roadmap/facets.py` | Temporal periods and shared facets; consumes community assignments |
| `research_roadmap/selection.py` | E1–E6, objective evaluators, deterministic greedy selection |
| `research_roadmap/pipeline.py` | Shared-pool experiments, comparison tables, plots, exports |
| `research_roadmap/evaluation.py` | Interfaces for independent relevance, milestone, branch, and order judgments |
| `tests/` | Unit and integration tests using small fixtures and an offline encoder |
| `scripts/build_notebook.py` | Regenerates the lightweight Drive-import notebook |
| `scripts/validate_notebook.py` | Executes the notebook locally with samples and synthetic embeddings; requires `requirements-dev.txt` |

The Python modules can be edited directly in `research_roadmap/`. A minimal Python run, after installing `requirements-colab.txt`, is:

```python
from research_roadmap.configuration import FrameworkConfig
from research_roadmap.framework import ResearchFramework

CONFIG = FrameworkConfig.legacy_h1()
CONFIG.data.papers_path = "/content/drive/MyDrive/s2_data/papers_final.jsonl"
CONFIG.data.references_path = "/content/drive/MyDrive/s2_data/references_final.jsonl"
runner = ResearchFramework.from_config(CONFIG)
result = runner.run_experiment("NLP", candidate_pool_size=1500, k=15,
                               methods=["E1", "E2", "E3", "E4", "E5", "E6"])
print(result.summary)
result.plot()
result.plot_years()

# Save reusable settings; per-run arguments are recorded in result.manifest.
CONFIG.save("experiment_config.json")
```

The notebook uses the pipeline's `retrieve_candidates(...)` and `run_experiment(...)` methods. A run constructs its configured candidate pool once; every selector shares its candidates, features, embeddings, and facet definitions. `compare_retrieval(...)` compares BM25, dense, and hybrid retrieval separately.

## Input formats and observation limits

CSV, TSV, JSONL/NDJSON, top-level JSON record arrays, and Parquet are supported. Text formats may be gzip-compressed. Parquet uses `pyarrow`; a JSON wrapper such as `{"papers": [...]}` uses `ijson` and `CONFIG.data.paper_schema.records_key="papers"`. CSV reference lists must contain JSON arrays rather than delimiter-separated strings.

Canonical metadata fields are `paper_id`, `title`, `abstract`, `year`, `venue`, optional `citation_count`, and optional `is_outside`. Common aliases such as `paperId`, `publication_year`, and `citationCount` are detected. Maps always specify **canonical field → input column**:

```python
from research_roadmap.configuration import PaperSchema, ReferenceSchema
CONFIG.data.paper_schema = PaperSchema(
    paper_id="id", title="name", abstract="summary",
    year="publication_year", venue="conference", is_outside="is_external")
# Each input row is an edge, with source citing target:
CONFIG.data.reference_schema = ReferenceSchema(
    citing_paper_id="source", cited_paper_id="target", mode="edge_list")
# For bibliography rows instead:
# CONFIG.data.reference_schema = ReferenceSchema(
#     citing_paper_id="paperId", references="references", mode="adjacency")
# Nested reference objects: CONFIG.data.reference_schema.reference_item_id = "id"
```

Generic `source`/`target` names require an explicit mapping because their direction cannot be inferred safely. IDs remain opaque strings, including leading zeros in CSV and `OA:W...` identifiers. Duplicate paper IDs retain the first row and are reported; choose `CONFIG.data.duplicate_policy="error"` for strict inputs. Duplicate edges, self-loops, invalid IDs, and invalid years are handled explicitly and counted. Missing years stay missing; a real title can supply text when the abstract is absent.

Inspection reports formats, columns, record counts, samples, missingness, duplicate IDs, year distributions, reference direction, endpoint coverage, degrees, dangling nodes, and bibliography status. It reads source files in multiple passes for complete inspection; allow time for Drive I/O.

The CSR graph contains every metadata ID and observed edge endpoint. An endpoint without metadata remains a graph node and is excluded from semantic candidates. An outside paper with real text may be eligible. To distinguish outside papers that already have metadata, provide an explicit `is_outside` field or mapping; this classification cannot be recovered from absent references alone.

Bibliography status distinguishes observed nonempty lists, observed empty lists, absent adjacency rows, and unobserved bibliographies. None establishes that a real paper has no references. An edge-list input cannot establish whether an absent source has an empty or missing bibliography.

## Features and graph fallback

Hybrid retrieval fuses each source's top `2 * top_n` results by default and retains separate BM25, cosine, RRF, and rank columns. E1–E6 use common candidate-pool min–max relevance; available graph values are normalized separately from missing entries.

- **Topic-weighted citations:** `I_q(p) = sum_{u -> p} max(0, cosine(q,u)) / max(1, observed_outdegree(u))`. Relevance is computed for every text-eligible paper admitted to the retrieval index, not only the candidates. Textless or unknown citing sources are excluded explicitly and their counts are reported. The denominator includes all observed references, even targets without metadata.
- **Year influence:** percentile of `log1p(citation_count)` within the publication-year cohort, expanding to nearby years up to a configurable radius. Sparse cohorts fall back to all known-year papers, with the fallback and cohort size recorded. Counts default to observed graph indegree; select `citation_count_source="metadata"` to use supplied counts.
- **Personalized PageRank:** runs on the full observed graph in the original **citing → cited** direction. Hybrid candidates seed it using their relevance weights. Defaults are follow probability 0.85, teleportation 0.15, absolute L1 tolerance `1e-8`, and 200 iterations. Dangling mass returns to the seed distribution. Nonconverged scores are unavailable.

The generic library graph composite uses topic importance only; the historical notebook preset uses .5/.3/.2 topic/PageRank/year weights; PageRank and year features are available for ablations or weighted combinations. Topic/PageRank availability conservatively requires an observed incoming edge from a scored citer, and PageRank also requires convergence. Observed-indegree year scores require positive incoming evidence; supplied metadata counts use their own availability. These are operational policies, not confidence estimates or claims of complete observation.

Availability flags, raw values, normalized values, and effective selector scores are exported. With the default content fallback, E2 substitutes content relevance where graph importance is unavailable. E6 retains E5's content and coverage terms and assigns no graph bonus to unavailable values. Thus when all graph evidence is unavailable, E2 equals E1 and E6 equals E5. Missing evidence never removes a candidate.

K-Means clusters and TF-IDF keywords produce provisional branch labels, representative papers, and year distributions. Temporal facets support fixed-width bins, quantiles, or explicit nonoverlapping inclusive intervals. Unknown years and years outside manual intervals receive no temporal coverage. Empty facets are omitted. Optional branch–period facets require both groups to be enabled.

## The six selectors

Let `n` be candidate count, `d` embedding dimension, `a` facet count, and `K` selection size. The costs below exclude common retrieval and feature preparation.

| Method | Selection rule | Time | Additional working storage |
|---|---|---|---|
| E1 | Top-K relevance | `O(n log n)` | `O(n)` |
| E2 | Top-K normalized relevance plus graph importance | `O(n log n)` | `O(n)` |
| E3 | MMR: relevance minus maximum cosine to selected papers | `O(Knd)` | `O(nd)` |
| E4 | Greedy query-weighted facility location using `max(0, cosine)` | `O(n²d + Kn²)` | `O(n² + nd)` |
| E5 | Greedy relevance plus saturated branch/time coverage | `O(Kna)` | `O(na + nd)` |
| E6 | E5 plus nonnegative graph importance | `O(Kna)` | `O(na + nd)` |

All methods also normalize the supplied candidate embeddings, costing `O(nd)` time/storage. Only E4 forms an `n × n` candidate similarity matrix. No corpus-wide pairwise similarity or dense adjacency matrix is constructed. E4–E6 validate nonnegative coefficients, weights, and coverage; their fixed monotone submodular objectives with a cardinality constraint have the standard greedy `1 - 1/e` guarantee. That guarantee concerns the specified objective, not scientific usefulness. MMR is outside this guarantee; its step scores are not labeled submodular marginal gains.

The corpus-level graph needs `O(V + E)` sparse storage. PageRank costs `O(iterations * (V + E))`; query-wide dense relevance and exact FAISS search cost `O(Nd)` for `N` indexed papers. Embeddings occupy about `4Nd` bytes on disk, and FAISS IndexFlatIP holds another vector copy in memory. Metadata, sparse BM25 postings, and vocabulary also use RAM. Several hundred thousand papers are a target scale; choose runtime memory and embedding batch size accordingly. No full-dataset performance benchmark is claimed.

## Caches, reproducibility, and exports

`CONFIG.cache.normalized`, `.retrieval` and `.derived` independently locate normalized data, text resources and derived graph/query artifacts. Each namespace has its own directory. Input contents and schema/settings determine normalization fingerprints; text, IDs, model/revision, preprocessing, and retrieval settings determine embedding/index keys. Embedding progress is flushed before the manifest advances, permitting resumption. A cache hit still hashes input files. Use one writer per cache; Hugging Face's model-weight cache is separate.

For reproducible experiments, pin `CONFIG.retrieval.revision` to a model commit and retain the exported `environment_freeze.txt`. Dependency ranges support installation, while the freeze records exact resolved versions. Every run records effective defaults, model identity, seed, candidate IDs, input fingerprint, graph scope/availability, facets, feature weights, timings, and environment information in `configuration.json`. Numerical or GPU differences may still alter near-ties. Exact score ties resolve by paper ID.

Each query has a safe filename directory with a configuration-derived identifier and UTC timestamp. Exports include:

- `E1_selected.csv/json` through `E6_selected.csv/json`: metadata, retrieval/graph scores, availability, branch/period, selection step, step score, and applicable marginal gain.
- `E*_chronological.csv`: year ascending, equal years by paper ID, unknown years last; `selection_step` still preserves algorithm order.
- `candidate_pool.csv/json`, `provisional_branches.csv/json`, and `facets.npz`.
- `experiment_summary.csv`, `configuration.json`, `environment_freeze.txt`, and an output `README.txt`.
- `comparison.png` and `selected_years.png` when plotting functions run.

Dataset inspection is included in the manifest and shown in the notebook. Summary metrics cover selection count, selector time, provisional branch/time coverage, mean relevance/importance, pairwise cosine, and graph-feature missingness. Shared preparation timings are recorded separately. Marginal gains use different objective units across methods.

## Ablations and external evaluation

Existing Python configuration options remain available for disabling graph features, branch facets, temporal facets or outside candidates, and choosing PageRank-only or year-only graph composites. No new research ablation workflow was added to the notebook. Graph components are controlled by `CONFIG.graph.importance.importance_weights`; facet switches are under `CONFIG.facets`.

`CONFIG.retrieval.exclude_outside_candidates=True` changes candidate eligibility while retaining the same full graph and scored-citer universe. It requires correctly supplied outside flags. This ablation necessarily changes the candidate pool; selectors within each run still share a pool. Setting retrieval's `include_outside=False` has a broader effect on the indexed/scored universe and is a different intervention.

External annotation CSVs use one resolved judgment per `(query, paper_id)`:

```text
query,paper_id,relevance,expert_branch,milestone,historical_development
```

`relevance` must be finite and nonnegative; the other three label columns are optional. Give acceptable alternative representatives the same `milestone` label. `evaluate_selection(...)` reports judged relevance and coverage of external labels; unjudged selections are counted rather than assumed irrelevant. `evaluate_retrieval(...)` reports known-positive recall and nDCG, explicitly treating unjudged entries as zero gain only for pooled retrieval diagnostics. Duplicate judgments must be adjudicated first.

Optional precedence annotations use `query,before_id,after_id`. `evaluate_order(...)` evaluates only pairs whose two papers occur in the supplied order. This is an integration interface, not an ordering optimizer or implemented human study.

Automatic cluster coverage and embedding diversity are diagnostics, not ground truth for reading-list quality. Runs use a retrospective snapshot; no historical “as-of-year” simulation or protection against future citation information is claimed.

## Checks and notebook regeneration

From the project directory, run:

```bash
python -m unittest discover -s tests -v
```

Tests cover loading/schema normalization, ID/edge handling, missing data, retrieval and caching, graph direction/availability, cohort and PageRank behavior, selection uniqueness and exact set sizes, MMR diversity, coverage marginal gains, experiment exports, and evaluation interfaces. The software test suite is run separately from notebook experiments. Test encoders are synthetic; passing tests does not validate research quality.

Source edits take effect after restarting/reloading the runtime; no notebook regeneration is needed. Only when editing notebook structure, install `nbformat` if needed and regenerate it:

```bash
python scripts/build_notebook.py
```

See [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md) for actual tests and environment limits.
Run a fresh-process notebook check with `python scripts/validate_notebook.py --backend faiss --executor python`.
A real Jupyter-kernel check uses `--executor kernel` (the default); it requires a
runtime that permits Jupyter connection-file security operations. The validator
uses disposable workspace caches and does not save executed notebooks or results.
The full dataset, pretrained model and live Google Colab/Drive have not been
validated locally.
