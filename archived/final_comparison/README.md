# Final E6 baseline comparison

The archived E6 configuration is 750 candidates, hybrid relevance divided by the best fused score, and a unit-weight pool min–max log citation term. Return the top 15 core papers. Optional display grouping has no effect on recommendation IDs or ranks. [Locked configuration](../focused/results/lock.json) · [Complete formulation](../focused/README.md)

## Methods

All query text and benchmark projections are frozen. The candidate universe is the same 130,855 core papers. All ranked results use ascending original paper ID to break score ties. Every system ranks up to 750 candidates and returns up to 15. BM25 and HiReview stop at positive scores. MiniLM scores the whole corpus. Citation-only uses the exact same 750 hybrid candidates as E6.

| Method | Score and settings |
|---|---|
| BM25 | BM25 over the indexed title and available abstract, with \(k_1=1.2\), \(b=0.75\), distinct query terms, and IDF \(\log[1+(N-n_t+0.5)/(n_t+0.5)]\). Use Unicode NFKC, case folding, and letter/number runs as in the final index. |
| MiniLM | Cosine between unit query and paper vectors from the cached all-MiniLM-L6-v2 index. Paper input is title plus abstract, with max 256 tokens and masked last-layer pooling. Use the same vectors as final E6. |
| Hybrid RRF (ISLE-style) | Equal sum of reciprocal ranks \(1/(60+r)\) for BM25 and MiniLM. Missing lexical rank contributes zero. Use the hybrid score as the output ranking. |
| Citation-only | Rank RRF's top 750 by incoming citation count from the observed core graph. The existing implementation applies pool min–max scaling to \(\log(1+c_i)\), which preserves the ordering by \(c_i\). All ties use ascending original ID. |
| HiReview retrieval | Compute title BM25 \(b_i\). Rank by \(b_i + \sum_{j\in N(i)} b_j\), with neighbor coefficient one and a single sum. \(N(i)\) contains core papers connected to \(i\) by at least one directed citation either way. See below. |
| Final E6 | Rank the same 750 hybrid candidates by \(u_i/\max_C u + \operatorname{MinMax}_C(\log(1+c_i))\), with fused score \(u_i\) and pool \(C\). |

### HiReview adaptation

The prior related-work report records v1 §4.1 Eq. 2 and the coefficient of one from the original setup. The code implements its unnormalized one-hop neighbor sum on title BM25. The project's saved review leaves graph direction and original tokenizer details unresolved. Here the adjacency is binary and symmetric, formed as \(A\lor A^\mathsf{T}\) from the observed core-to-core citations, with self-edges removed. Reciprocated links count once. Use the project's tokenization and BM25 parameters, with document lengths and frequencies recomputed over core titles. A paper without recorded neighbors retains its title score. A paper with zero title score can enter via neighbors. The code validates that directed column sums equal the original E6 indegrees before symmetrizing. [Original formulation summarized in the project review](../independent_research/03_closest_related_work_analysis.md) · [HiReview v1 Eq. 2](https://arxiv.org/html/2410.03761v1#S4.SS1)

HiReview's reported experiments use a review-derived graph and a generation setting with depth 200. This comparison instead uses the shared corpus graph, query text, depth 750 and output budget 15. The adaptation evaluates the retrieval component alone. It uses observed links as they exist in the static snapshot. Auxiliary IDs lack core titles and contribute no score. The main BM25 baseline uses title plus abstract. Its contrast with HiReview combines a change of text field with the use of graph neighbors, so it cannot isolate the effect of adding neighbors.

## Saved evidence and new work

| Artifact | Reused or added |
|---|---|
| [Earlier refinement scores](../refine/results/summary.csv) | Reused BM25 and MiniLM top-15 metrics at all four panels. Their archived pool was 200. Moving the cutoff to 750 leaves a direct ranking prefix unchanged. The new pass obtains candidate recall and fill at the common cutoff. It checks ordered top-15 ID parity for all 139 test and transfer queries for each text baseline. Development retains the archived top-15 metrics with the same feature settings. |
| [Final-study scores](../focused/results/summary.csv) | Reused Final E6 at all panels, RRF at all panels and citation-only on the three evaluation views. The development RRF prefix came from depth 1,500. The top-15 IDs match the 750 prefix, and candidate recall is recomputed at 750 from the saved pool. |
| New scoring | HiReview retrieval on all 228 queries, and citation-only on the 89 development queries using the frozen RRF prefix and the same log-count normalization. The strict transfer view scores the same predictions against the smaller reference view. |

[Detailed comparison](comparison.md) · [Family means](results/summary.csv) · [Query-level scores and provenance](results/query_metrics.csv) · [Ranked paper IDs for all methods](results/predictions.json) · [Paired deltas](results/paired.csv) · [Timing table](results/costs.csv) · [Artifact fingerprints](results/run.json)

## Reproduce on CPU

Extract the unchanged **e6_final.zip**, and put the **final_comparison/** folder alongside **focused/**, **refine/**, and **OldMethod/**. Copy the prior service index into the work directory as **service/**. Copy **references_final.jsonl** from **MyDrive/s2_data** locally. Use the same Python environment as the archived study, including NumPy, SciPy, pandas and regex. For the earlier code in OldMethod, add the directory to PYTHONPATH when working from PowerShell.

~~~powershell
$env:PYTHONPATH=".;OldMethod"
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python -m final_comparison.added PREVIOUS_ROOT REFINEMENT_ROOT FINAL_ROOT/cache.npz references_final.jsonl new-results
python -m final_comparison.consolidate new-results
~~~

PREVIOUS_ROOT, REFINEMENT_ROOT and FINAL_ROOT are the original Drive folders **IntroDS_3_comparison_20261213**, **IntroDS_3_E6_refinement**, and **IntroDS_3_E6_final**. Choose a fresh destination. The second command can also regenerate tables directly from the delivered raw results. No re-encoding is needed. The recorded input hashes in **run.json** identify the exact projections, references, cache and service manifest used. The original releases are preserved.
