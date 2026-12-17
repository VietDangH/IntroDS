# 3 · Development and ablations

The final decision used the 89 Zhu development topics only. Tables show linked-family means at 15. M counts different papers matched to different paths, H counts known papers and U = M + 0.25 H. Every stage used the preference order and 0.05 tolerance in the [plan](../plan.md). Reported differences on this panel are selection evidence and are subject to tuning optimism.

## A. Find the candidates

| Method at depth 200 | Pool hits | M text | U text | M with year | U with year |
|---|---:|---:|---:|---:|---:|
| BM25 | 2.607 | 0.518 | 0.658 | 0.740 | 0.947 |
| MiniLM | 2.843 | 0.671 | 0.844 | 0.809 | 1.022 |
| SPECTER2 | 2.858 | 0.515 | 0.650 | 0.626 | 0.789 |
| BM25 + MiniLM | 3.103 | 0.695 | 0.880 | **1.049** | **1.323** |
| BM25 + SPECTER2 | 3.113 | 0.691 | 0.874 | 0.948 | 1.212 |
| Double BM25 with SPECTER2 | 3.049 | 0.606 | 0.768 | 0.862 | 1.104 |
| Double SPECTER2 with BM25 | 3.177 | 0.584 | 0.740 | 0.873 | 1.119 |

All fusions use reciprocal ranks with offset 60. The common year signal gives positive-degree papers their within-cohort percentile. Both equal fusions retrieved similar numbers of known papers. Their text-only U values were within 0.006 of one another. Under the common citation bonus the gap was 0.111. The development choice therefore depends in part on downstream ranking. Higher pool recovery alone did not predict the best reading list.

| MiniLM fusion with year | Pool hits | M | H | U |
|---|---:|---:|---:|---:|
| 75 | 2.035 | 1.059 | 1.104 | **1.334** |
| 200 | 3.103 | 1.049 | 1.095 | 1.323 |
| 500 | 4.681 | 0.985 | 1.031 | 1.243 |

The larger pools admit more reference papers and more competitors. Pool-local scaling also changes. Retain 75 for this list budget. This is the smallest tested pool and the data do not establish a global optimum.

The original screened E6 achieved M 0.510 and H 0.575 from 1.322 pool hits. Removing screening while retaining the original encoder and selector raised M to 0.990 and H to 1.099 from 3.113 pool hits. This intervention also changes RRF ranks, candidate competition and list fill.

## B. Cross the graph signal with coverage on the fixed 75

Cells report U at weight one. Branch means original K-means. Time means one bin per publication year. Complete values for each cell and topic appear in [development.csv](../results/development.csv).

| Importance | Neither | Time | Branch | Both |
|---|---:|---:|---:|---:|
| None | 0.880 | 0.921 | 0.854 | 0.867 |
| Count | 1.141 | 1.140 | 1.140 | 1.113 |
| Log count | **1.495** | 1.474 | 1.468 | 1.447 |
| Year percentile | 1.334 | 1.314 | 1.254 | 1.281 |
| Year percentile rescaled locally | 1.349 | 1.322 | 1.322 | 1.320 |
| Topic-weighted incoming mass | 1.154 | 1.126 | 1.101 | 1.086 |
| Full original composite | 1.236 | 1.222 | 1.194 | 1.194 |

Starting from the original objective on the new pool (1.194), dropping both facets adds 0.042. Dropping graph information alone loses 0.327. Dropping both graph and facets loses 0.314. The joint change differs from the sum of the separate changes. More importantly, the time-only increment is +0.041 with no graph and −0.021 with log counts. The decision to remove time depends on the other components.

With no facets, raw count gives M 0.895, log count 1.178 and the original composite 0.971. Logarithms compress extreme citation gaps before the same min–max transform. The experiment supports this simpler transformation here. It does not isolate a causal effect of PageRank within the old composite.

## C. Refine the score and recheck coverage

| Relevance transform | Weight 1 | Weight 0.5 | Weight 2 |
|---|---:|---:|---:|
| Min–max | 1.495 | 1.216 | **1.565** |
| Square root after min–max | 1.533 | 1.358 | 1.572 |
| Average rank scaled to [0,1] | 1.451 | 1.291 | 1.511 |

Min–max at weight 2 was the first setting within 0.05 of the best. Weight 2 was the search boundary. It is a selected operating point, with no assertion that stronger citation weighting would be beneficial.

Rechecking the objective gave U 1.565 without facets, 1.538 for time, 1.564 for branch, 1.5105 for both, 1.565 for MMR and 1.565 for coarse coverage. MMR subtracts 0.3 times the highest positive cosine to any earlier choice. Coarse coverage uses three clusters and five-year bins. Neither additional computation nor forced variety earned a higher selection priority. Equal aggregate results can mask changed lists.

**Decision.** Freeze the additive model with M 1.226, H 1.358 and recall 15.85%. The [lock](../results/lock.json) records the configuration and fingerprint. The final method has no clustering or time targets. Distinct-direction representation is measured externally and remains an empirical property. The benchmark provides no basis for claiming implicit direction discovery.

[Family means](../results/development_summary.csv) · [Transform and coverage grid](../results/refinement.json) · [Post-lock checks](05_evaluation.md)
