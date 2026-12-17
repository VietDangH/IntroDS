# 12 · A future implementation plan, conditional on research decisions

**Status.** No baseline, index, trained model, taxonomy or recommendation engine exists as a result of this investigation. This is a proposed order of work. It assumes no fixed spending limit. CPU is preferred when sufficient, Colab CPU/GPU are available, and rented GPU time would need a demonstrated scientific reason. Open, locally usable models are preferred. The main tests do not require paid APIs.

## Proposed sequence

| Future stage | Reusable artifacts and first checks | Decision to proceed |
|---|---|---|
| 1. Freeze the evaluation problem | Copy no source text into public outputs. Record hashes, DOI/arXiv policy, paper masks, exact survey links, paths before/after projection and a split manifest. Keep benchmark artifacts in a separate evaluation namespace. Validate group and pair counts against [05](05_exploratory_data_analysis.md). | Confirm permitted academic use and the evaluation release. If strict holdouts lack enough contexts, limit claims to descriptive comparisons. |
| 2. Validate the evaluator | Hand-constructed toy covers for perfect, empty, missing, duplicated, collapsed, nested, split and merged cases. Check label permutation, path order, one-to-one matching and abstention. Use no real predictions to choose the metric. | Stop if duplication improves the declared alignment, missing papers vanish from denominators or a non-core ID can appear in any display role. |
| 3. Establish controls | Core text view, lexical postings, static incidence and optional single frozen document matrix. Start with lexical search, simple factor groups, Eliot-style adaptation and a soft assignment control. Add a frozen query encoder and an instruction control. | Determine discovery loss, supplied-set quality and computation on common pools. If display failures come mainly from missing candidates, prioritize broadening before complicated grouping. |
| 4. Test the central question | Contrast matched papers across source topics and test additional memberships at comparable assignment rates. Log alternatives and evidence spans separately from labels. | Prefer the simplest control if query swaps, different thresholds or a matching change erase gains. Report the negative result. |
| 5. Test alternative access strategies | Map-first global text organization, then core direct links, core coupling and auxiliary IDs. Compare global routing with local refinement. Test direction-first exploration under equal search and token budgets. | Pay for a global map only if it improves discovery or amortizes its cost for a plausible query workload. Require benefits beyond the shuffled graph and hub controls. |
| 6. Learn only with valid support | Cache training-only symmetric features, survey split hashes and fold-specific model states. Fit a small logistic comparator before a contrastive variant. | If purged folds contain too few independent contexts or improvements fail to survive held-out families, stop before neural adaptation. |
| 7. Confirm and report | Lock code, model, parameters, budgets and environment. Run paired held-out evaluations once per registered condition. Retain source-wise failures, uncertainty, query cost, attrition and ablations. | Claim only what the public labels support. If the test influences changes, move those changes into a new development cycle. |

A minimal research prototype, if approved later, could offer one request interface over interchangeable discovery and organization modules. It could also accept a supplied unranked paper set for testing. This would let a future team measure the same query under different approaches. A permanently fixed retrieval-first architecture is unnecessary.

## Cost model and units

Inputs below come from [01](01_dataset_understanding.md) and [05](05_exploratory_data_analysis.md). Use N = 130,855, V = 766,037, M = 5,519,091, and 2,474,686 internal edges. MB and GB are decimal, MiB and GiB binary. These are calculated storage or arithmetic budgets, not measured runtime or peak usage. They exclude framework overhead unless specified.

### 1. One-time input preparation

* **Source reads.** One pass over the three final files reads 753,141,962 bytes. A text-only pass reads 221,552,795. Sequential parsing and hashing are CPU and storage operations. For measured effective throughput r MB/s, the input term is about 753/r seconds, plus processing not overlapped with reading. The supplied inspection observed 56.26 seconds and 0.776 GB RSS at one point for a different streaming audit on Colab. Neither predicts a production peak or encoding rate.
* **Keys.** A 32-bit integer fits every observed ID. One dense ID vector of length V needs 2.92 MiB. Three one-byte masks cost about 2.19 MiB. Original strings, dictionaries, offsets, joins and provenance add memory. Keep the immutable sources and one compact mapping. Do not count a Python dictionary as four bytes per entry.
* **Text access.** Let u be the actual count of distinct term–paper pairs under a selected tokenizer. Simple 32-bit doc ID plus 32-bit frequency postings cost about $8u$ bytes before vocabulary, offsets or positions. As a sizing example, 100 distinct retained terms per paper would give about 100 MiB of payload. This is an assumption, not a measured vocabulary rate. Use a future sample to estimate u. The median 172 whitespace words per nonblank abstract is insufficient to predict tokenized length or total index size.

### 2. One-time representations, plus rebuilds for new snapshots

| Representation | Calculated payload and dominant work | Device and implications |
|---|---|---|
| Core-to-all incidence | Binary CSR with implicit ones and int32 columns/row pointers costs 21.55 MiB. Adding float32 values gives 42.61 MiB. Weighted forward and transpose together use 87.64 MiB. | CPU. Linear construction in M+V with integer keys. Suitable for sparse access. |
| Internal core citation matrix | 19.38 MiB with int32 indices and float32 weights. Can instead view core columns of full incidence. | CPU. Avoid paying twice for redundant edge copies unless orientation makes it useful. |
| Explicit shared-reference contributions | 1,611,554,416 unordered pair contributions before deduplication. Two int32 IDs and one float32 weight would cost 18.01 GiB if all emitted simultaneously. | A warning about naive projection, not a lower bound for every algorithm. Use restricted intersections or blocked sparse products. |
| Dense N by N array | 17,123,031,025 cells, 63.79 GiB for one float32 matrix. | Unnecessary for exact query scans. A global all-pairs clustering plan would need a different memory analysis. |
| One paper vector per core at width 768 | 100,496,640 components. 383.36 MiB float32, 191.68 MiB float16. Separate independently encoded views multiply this cost. | GPU optional for encoding, CPU feasible for storage and exact scans. Span vectors multiply storage by the mean spans retained per paper. Compare on local pools before caching them globally. |
| Optional learned graph states | V × 128 float32 values would take 374.04 MiB per layer before gradients and optimizer buffers. A core-only state would take 63.89 MiB. Width 128 is an illustration. | A dense per-edge message of width 128 for all edges simultaneously adds about 2.63 GiB. Use sparse aggregation or batches only if a learning target is justified. |

**Encoding scenario.** The [SPECTER2 base configuration](https://huggingface.co/allenai/specter2_base/blob/main/config.json) has 12 layers, width 768, feed-forward width 3,072 and 512 position slots. The [published base files](https://huggingface.co/allenai/specter2_base/tree/main) list a roughly 440 MB weight file. Include the appropriate [paper and query adapters](https://huggingface.co/allenai/specter2_adhoc_query) and record the revisions and input order.

For a dense transformer of this shape, counting multiply and add separately, a forward pass at padded length L is roughly $12(24Ld^2+4L^2d)$ operations for the main projections, feed-forward blocks and attention products. This omits adapters, embeddings, normalization, transfers and batching overhead. Uniform L = 128, 256 or 512 implies approximately 2.92, 6.01 or 12.65 petaflop of total work across N. These are load scenarios, not a chosen truncation policy. Variable-length batching and the measured subword distribution matter.

At a hypothetical sustained 10 or 100 documents per second, one full encoding would take 3.64 hours or 21.8 minutes. Neither rate has been measured on this machine. Use a future timed sample with actual padding, precision and transfer to extrapolate. CPU is sufficient for lexical, sparse, statistical and metric work. Try a Colab GPU for batched encoding before considering rentals. For illustration, one float16 attention tensor of shape batch 16 × 12 heads × 512 × 512 would consume 96 MiB. Peak inference memory also includes weights, other activations, runtime buffers and kernels. Start from an available device, measure the peak, then adjust batch size.

### 3. Training, only if supported

* **Factor models** fit document–term structure even without labels. With u nonzeros, vocabulary v, rank k and I iterations, a common sparse alternating scheme costs approximately $O(I[uk+(N+v)k^2])$ and stores factor arrays of order $(N+v)k$. Record convergence and multiple starting seeds.
* **Conditional linear model.** At most 43,787 within-survey pair observations and 1,224 contrasting contexts precede any holdout. A float32 feature matrix with 32 columns would use 5.35 MiB. A pass reads roughly 1.40 million scalar features plus contrast rows. CPU is adequate for the fit. Feature computation and repeated folds can dominate. A few thousand pairs derived from the same papers do not equal thousands of independent research topics.
* **Optional neural adaptation.** For P trainable parameters, float32 weights, gradients and two Adam moments require roughly $16P$ bytes before activations or mixed precision copies. An illustrative 110 million parameter full fit costs about 1.64 GiB of these states, plus activations. A small adapter reduces optimizer state but still needs backbone activations during backpropagation. A rough dense training pass is about three forward passes per sequence. Multiply by actual training examples, encoded sequences per example, epochs and folds. Avoid re-encoding the same 1,605 unique matched papers for every pair when using frozen features.
* **LLM use.** A hypothetical 8-billion-parameter checkpoint has about 16 GB of two-byte weights or 4 GB at idealized four-bit packing, plus quantization metadata, attention cache and workspace. Several generated descriptions per paper scale with the number of aspects and tokens. This is optional work. Neither a local language model nor an API is a prerequisite for public evaluation.

No rental duration can be inferred from parameter count. Budget only after an authorized pilot measures effective throughput and incremental performance. For hourly rate h and measured hours t, device cost is ht excluding setup and storage. Paid API scenarios would require input/output token counts and current pricing for a named provider. No price or purchasing decision is assumed.

### 4. Recurring online inference

| Query operation | Estimated cost per request |
|---|---|
| Lexical retrieval | Sum of posting lengths for the actual query plus selection of results. No encoder call. |
| Dense search | One short-query encoding and 100,496,640 multiply–accumulates for an exact scan at width 768, reading about 383 MiB in float32. A bandwidth estimate is bytes divided by effective bandwidth. Top selection and query encoding add latency. |
| Local grouping | n papers require at most $n(n-1)/2$ distinct unordered similarities. At n=1,000 a dense float32 matrix takes 3.81 MiB and an ordinary full Gram product uses about 768 million multiply–accumulates. This is a sizing example, not the display count. |
| Conditional span matching | Reuse cached spans where available. Otherwise encode the chosen papers. Span pooling scales with nLd for L spans each, plus pair construction. An instruction prefix that changes every paper's input needs n new passes per topic. |
| Graph expansion | Sum of rows and inverse postings touched. Visiting an 11,052-source hub can dominate. A full sparse iteration scans up to M incidences per direction. Log passes, truncation, and lost candidates. |
| Labeling and refinement | Extractive labels scale with local text length. Generative descriptions add prompt processing and sequential decoding for each call. Report search rounds and total tokens. |
| Offline map amortization | If global work costs F more upfront and saves positive time Δ per request at comparable quality, the break-even workload exceeds F/Δ requests per snapshot. No positive saving means no time-based break-even. |

### 5. Evaluation and storage across runs

For 156 discovery requests, a single exact scan per topic multiplies about 15.68 billion vector components and would read about 58.4 GiB if streamed separately in float32. Reuse across a batched matrix product can reduce memory traffic. Supplied-set scoring enumerates at most 43,787 pairs in the audited exact mapping. The largest provided set has 107 papers. Group matching depends on the larger number of groups cubed for a standard dense assignment solver. Bootstrap resampling can operate on cached survey statistics, without rerunning encoders. More methods, seeds, cutoffs and folds multiply cost. Reuse a common pool only where the comparison requires it.

With one base model, one float32 paper matrix, weighted incidence in two directions, the three input files and illustrative postings, raw payload is roughly 1.8 GB before dictionaries, vocabulary, model adapters, logs and intermediate data. A first CPU environment with several GB of working memory and several GB of discretionary storage is plausible for streaming and sparse controls. Measure RSS, disk, padding, device peak and wall time independently. The prior 12.29 GB Colab availability was a past observation, not a guarantee.

## Reproducibility and stopping rules

Pin data hashes, local code revision, release terms, query source, preprocessing, model checksum, dependency lockfile, hardware, precision, seeds, masks, cutoffs, eligibility validation, all candidate budgets and per-query outcomes. Keep configuration changes versioned. Store scores and provenance without duplicating copyrighted full text. A failed hash, leaking survey input, unresolved identity conflict in the strict track or ineligible output invalidates the affected run. Missing evidence should narrow a claim, never become an automatic zero-quality label.

The next consequential choice is whether to prioritize a controlled study of overlapping assignments, or invest first in broader discovery if reference recovery proves limiting. A useful initial milestone is a locked public protocol with interpretable coverage, then a separately authorized small feasibility study. No final architecture, GPU purchase, training commitment or output size has been selected.
