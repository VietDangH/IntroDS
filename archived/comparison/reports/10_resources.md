# Computation, reproducibility and failure log

## One-time and reusable work

The actual run used Google Colab, one Tesla T4, two virtual CPUs and about 12 GiB host RAM. Python 3.13, PyTorch 2.14.1+cu130, NumPy 2.4.6 and other package versions are recorded in [environment.json](../results/environment.json). Training, fine-tuning and paid model APIs were unnecessary. The numerical representation came from [SPECTER2](https://huggingface.co/allenai/specter2_adhoc_query) using frozen pinned document and ad hoc query adapters. Forward passes used FP16 on the T4, then CPU float32 normalization. The original local demonstration used CPU inference. Small numerical differences close to thresholds or ties remain possible.

| Stage | Measured elapsed | Scope |
|---|---:|---|
| Hashing, exclusion checks, split and SQLite preparation | 197.6 s | Includes staging the lexical database to Drive |
| Paper encoding job | 782.4 s | 130,855 papers, 32 length-sorted blocks, including setup and checkpoint writes |
| Reassemble verified vector blocks and lexical database | 17.0 s | Local read-only view in exact ID order |
| Query encoder initialization | 18.7 s | Separate worker during paper preparation |
| Index verification and opening | 4.3 s | Includes reference hash and query cache verification |
| Full graph, cohort scores and CUDA sparse setup | 11.1 s | 766,037 nodes, 5,519,091 directed edges |
| Development predictions | about 21 s | 89 surveys, all eight candidates |
| Held-out predictions | 87.9 s | 67 surveys, all primary methods, baselines and primary sensitivities |

Timers overlap. Adding these figures would not recover wall-clock duration. Model downloads, Colab authorization, supplementary runs and packaging are separate. Length-sorted batches of up to 64 reduced padding. The block timers sum to 771.3 s. The paper encoder reported peak PyTorch allocated memory of about 847 MiB. This excludes GPU context, allocator reservations, other processes and later PageRank. No peak host-memory benchmark was collected. The float32 matrix uses 383.36 MiB plus its header. SQLite occupied about 586 MiB. The GPU job recorded 109 texts longer than 512 positions. Lexical matching still uses complete fields.

The source files matched the prior audited SHA-256 values. The pre-existing 1,024-dimensional cache had matching sorted IDs and unit norms but no configuration or completion manifest. Reconstructing its expected key from the supplied notebook settings and current texts produced a different directory key. [Cache audit](../results/cache_audit.json) records both keys. There is no assertion about what generated those vectors. Using them as if paired with the current query adapter would invalidate the experiment. The new paper and query vectors, lexical database, frozen split, and checkpoints were reused across methods and sensitivities.

## Per-query work

The median separate query-encoder call was 52.5 ms and the 95th percentile was 88.7 ms across the 156 topics, during concurrent offline work. The comparison then reads cached query vectors. It uses one thread for BLAS and OpenMP, NumPy for search scans, CPU K-means and float64 CUDA sparse operations for PageRank.

| Primary pipeline | Mean | Median | 95th percentile |
|---|---:|---:|---:|
| Common screened topic retrieval | 103 ms | 84 ms | 164 ms |
| E6 ordinary retrieval, graph, facets and selection | 197 ms | 183 ms | 292 ms |
| Current retrieval, paired search and validated map | 313 ms | 126 ms | 1,124 ms |
| Combined using current search, importance and soft coverage | 369 ms | 211 ms | 1,182 ms |

These are **sums of measured reusable stage times per survey**, followed by summaries over all 67 held-out topics. They exclude model loading, uncached query encoding, set export and scoring. For E6 sum retrieval, ordinary graph, ordinary facets and E6. For Current sum retrieval and the original map run, including evidence validation. For Combined add paired-pool graph time and soft selection to Current. When a graph is shared, charge the ordinary graph time once to each standalone comparison. The selector timings include prefixes through 30 when available. The current map is validated at 15 and recomputes selection separately at each size. Combined could avoid map rendering work in a set-only deployment. These are conditional cost estimates from stage measurements, not isolated service latency benchmarks. The command that prints all three sets shares work and also computes control features.

Counts explain the large tails. Search made 202 semantic matrix scans across the 67 queries, with median one and maximum nine. Each scan costs about 100.5 million multiply–accumulates. The primary ordinary graph composite took 56 ms at the median and had observed graph evidence for an average 74.0% of the candidates across nonempty pools. All nonempty ordinary PageRank computations converged. Neither graph use nor search effort is equal wall time. The paired budget constrains assessed candidates and still permits multiple full-vector scans.

## Checks and unsuccessful directions

* A full-graph synthetic-seed check of GPU PageRank versus the historical CPU function converged in 25 iterations on both. All six selectors agreed on the test fixture. Maximum absolute PageRank error was below 2.6 × 10⁻¹⁷. One warm GPU iteration sequence took 0.10 s versus 2.37 s for CPU during concurrent encoding. This is a parity check and a single timing observation. The runtime warns that PyTorch sparse CSR support is beta.
* The adapter library emitted its startup warning about inactive adapters during reset. The encoder checks the active adapter before each actual forward pass. The earlier local switch test and the full run found no activation failure.
* A local rehearsal caught a duplicated field in the diagnostic exporter. It was corrected before starting the measured runs. The delivered package includes 24 passing offline tests. An independent recomputation using a separate maximum-matching implementation reproduced the main known-hit and matched counts across 712 development and 4,355 held-out rows, plus 536 additional mechanism rows.
* The two proposed OldMethod changes failed to beat E6 on development. The integrated coverage term failed to improve the principal external outcome. The primary renewal comparison produced no list differences. Complete ungated sensitivity results are reported separately to preserve the distinction between a preplanned check and an exploratory follow-up.

**Recorded measurements** · [Blocks](../results/blocks.json) · [Initialization](../results/initialization.json) · [GPU parity](../results/gpu_check.json) · [Per-topic timing and counts](../results/test_diagnostics.json) · [Summary](../results/diagnostics.json).
