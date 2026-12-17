# 1 · What needs to change in E6?

**Task.** Select a small set of core papers relevant to a topic, with distinct representatives across its important directions. A strong system should cover different documented directions while still recovering individual papers. A label, temporal spread or citation trail has no value in the evaluation by itself.

## Baseline identity

The reference is the E6 adopted in the previous study. The historical [notebook and code](../../OldMethod/README.md) used a Qwen configuration, a 1,500-paper default and a different retrieval adapter. The adopted [controlled version](../../comparison/reports/06_old_final.md) used [SPECTER2](https://huggingface.co/allenai/specter2_adhoc_query), screened reciprocal rank fusion and a 200-candidate ceiling. We retain that exact baseline as E6_reference. E6_open changes only the screen and resulting ranks. E6_target transplants the original selector to the optimized candidate pool. Even if the pool uses another encoder, the full E6 controls retain SPECTER2 for topical graph scores and branch fitting.

The original [selector](../../OldMethod/research_roadmap/selection.py) greedily maximizes the sum of min–max fused relevance and nonnegative graph importance plus saturated cluster and calendar-year coverage. On a fixed candidate set both facet families together are worth at most two units. Modular scores can sum to 30 for a 15-paper list. A positive graph contribution can therefore be consequential even when coverage rarely changes an external score.

The [graph adapter](../../comparison/legacy.py) uses topic-weighted incoming citation mass, personalized PageRank following citing-to-cited edges and the percentile of observed incoming counts among same-year core papers. It rescales observed components within the pool, combines them with weights 0.5/0.3/0.2 renormalized for availability and rescales again. Missing graph evidence earns zero bonus in E6. The topic mass divides a core citer's positive cosine by its entire observed bibliography size. PageRank uses 0.85 follow probability and seed redistribution at dangling nodes. Outside targets are valid structural endpoints only.

The legacy branch bonus uses up to five K-means clusters on unit SPECTER2 vectors with ten starts and seed 42. Its temporal counterpart uses annual bins. Each first-covered label earns one divided by the number of observed labels in its family. No repeat credit is awarded.

## Prior evidence and open questions

Before changes, the prior release passed its integrity verifier, including checks on source hashes, development choice, list IDs, aggregates and bootstrap outputs. [Previous held-out results](../../comparison/reports/07_results.md) are exploratory evidence here.

| Component | Prior observation | Test in this phase |
|---|---|---|
| Cosine ≥ 0.80 or exact normalized topic | Only 190 of 976 held-out positives passed. 31 of 67 lists underfilled. | Keep the historical gate as a control. Test an ungated top list on the same representation and additional representations. |
| Retrieval | Removing the gate raised E6 from 1.037 to 1.582 distinct matches at 15. Candidate quantity and ranking both changed. | Cross BM25 and two pretrained encoders, fuse with different rank weights and vary candidate depth. Report pool recovery apart from final matches. |
| Graph | Removing importance cost 0.220 matches. Using only the positive-degree year percentile tied the full composite but changed 33 lists. | Test counts, damped counts, two percentile normalizations, topical incoming mass and the full graph. Compare each under four coverage settings. |
| Facets | Removing both cost only 0.017 matches on the screened panel. | Repeat after changing retrieval. Include coarser labels and replace explicit facets with a marginal redundancy penalty. |
| Selection | Min–max scores can be dominated by an extreme candidate. Strong graph weighting can favor generic classics. | Compare relevance transformations and graph scales. A purely additive score permits exact top-k selection. |
| Extra search | Paired renewal changed no 15-paper lists relative to always keeping searches open. | Retain one-pass retrieval. No support for paying for repeated branch-specific vector scans in this optimization. |

Standalone deletion effects cannot show that two components are jointly dispensable. The factorial tests below therefore include the no-graph/no-facet corner, each graph by itself, and conditional changes to the final selector. The goal is a justified operating point, not an exhaustive optimum.

## Reuse and version control

The original documents, reference rows, implementation and stored comparisons were used read-only. Reassembly reproduced the previous SHA-256 digests for the 768-dimensional paper matrix and lexical database. We use the same exact-ID order, query cache and 5,519,091-edge graph semantics. The prior 1,024-dimensional cache failed the historical configuration-key check, so its vectors cannot safely be paired with queries. The separate 384-dimensional control uses the pinned historical MiniLM preset. All new work lives under this refinement directory and its own Drive root.
