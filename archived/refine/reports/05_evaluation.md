# 5 · Locked evaluation and diagnostic comparisons

The method was locked at 09:33:08 UTC, before the evaluation jobs began at 09:33:41. A fresh implementation reproduced every cached final top-30 sequence across 139 topics. On Zhu, both archived E6 controls reproduced all 67 original ordered top-15 lists each. These checks test implementation consistency. They do not confer statistical independence.

The full transfer assessment covers 71 linked topics in 55 families with 1,104 core reference instances. The strict subset retains 26 topics, 24 with links in 24 families, and 232 reference instances after excluding related families and reused assessment IDs. The old Zhu panel has 65 linked topics in 59 families with 976 instances. The strict view is a subset of transfer. All three use a static corpus.

## Transfer at 15

M denotes distinct paper–path matches. H denotes known hits. Recall and pool recall use the eligible references as denominator. Breadth counts touched paths even when one paper touches several. The last column repeats M after imposing the stricter transfer filter. The [complete table](../results/summary.csv) includes candidate sizes, spread, support, average distance, underfill and zero-hit cases.

| Method | M | H | Recall | Breadth | Pool recall | Strict M |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.605 | 0.777 | 7.1% | 11.4% | 24.6% | 0.375 |
| SPECTER2 | 0.671 | 0.853 | 8.1% | 12.3% | 29.0% | 0.583 |
| MiniLM | 0.880 | 0.998 | 8.4% | 15.4% | 32.1% | 0.583 |
| BM25 + SPECTER2 | 0.867 | 1.121 | 10.1% | 15.7% | 31.4% | 0.792 |
| BM25 + MiniLM | 0.908 | 1.114 | 9.7% | 15.5% | 32.8% | 0.625 |
| SPECTER2 fusion + year percentile | 1.241 | 1.574 | 13.3% | 20.0% | 31.4% | 0.875 |
| Original E6, screened | 0.548 | 0.758 | 6.0% | 9.3% | 9.6% | 0.292 |
| E6, unscreened | 1.318 | 1.691 | 14.5% | 21.2% | 31.4% | 0.917 |
| Original selector on chosen 75 | 1.371 | 1.715 | 13.9% | 21.9% | 24.1% | 0.875 |
| Original graph alone on chosen 75 | 1.344 | 1.697 | 13.8% | 21.1% | 24.1% | 0.875 |
| Positive year percentile on chosen 75 | 1.344 | 1.661 | 13.6% | 21.3% | 24.1% | 0.917 |
| Final plus original coverage | 1.633 | 2.041 | 17.2% | 25.8% | 24.1% | 0.958 |
| Final score on SPECTER2 fusion, 200 | 1.668 | 2.186 | 17.4% | 24.9% | 31.4% | 1.000 |
| **Final** | **1.636** | **2.044** | **17.2%** | **25.5%** | **24.1%** | **0.958** |

The simple text baselines use up to 200 candidates and preserve rank order. Their pool recovery cannot be compared directly with 75-candidate recovery as an encoder test. On the same 75, dropping the citation bonus yields the MiniLM fusion's text-only prefix and reduces M by 0.729. Dropping the already absent facets is an identity check. Restoring them changes 36 of 72 sets, yet their M difference is only 0.003. Two procedures can yield nearly identical summary scores and different advice.

## Where does the difference come from?

On full transfer the path from screened E6 to Final adds 0.770 matches by opening the screen, 0.053 by changing both representation and depth under the full selector, and 0.265 by replacing the selector on that pool. The sum is 1.088. This is an order-dependent decomposition. Changing the selector first on the open SPECTER2 pool gives 1.668, slightly above Final. This evidence supports the simpler score more strongly than a claim of encoder superiority.

The original screen underfilled 36 of 72 lists and returned 12 empty lists. Final filled every list. Among 71 linked topics Final missed every known reference for 16, against 18 for open E6 and 42 for screened E6. On strict transfer Final missed all known references on 9 of 24, versus 8 for open E6. Sparse reference evidence makes these important failure signals imperfect.

| Final minus control at 15 | ΔM [paired 95% interval] | Family wins / ties / losses | ΔH [paired 95% interval] |
|---|---|---|---|
| Full vs screened | +1.088 [0.718, 1.491] | 33 / 19 / 3 | +1.286 [0.852, 1.747] |
| Full vs open | +0.318 [0.103, 0.542] | 19 / 30 / 6 | +0.353 [0.095, 0.617] |
| Full vs original selector on 75 | +0.265 [0.109, 0.439] | 15 / 38 / 2 | +0.329 [0.148, 0.529] |
| Full vs final score on SPECTER2, 200 | −0.032 [−0.277, 0.220] | 11 / 30 / 14 | −0.142 [−0.448, 0.164] |
| Strict vs screened | +0.667 [0.333, 1.042] | 12 / 11 / 1 | +0.708 [0.333, 1.125] |
| Strict vs open | +0.042 [−0.208, 0.292] | 3 / 18 / 3 | −0.042 [−0.333, 0.250] |
| Strict vs original selector on 75 | +0.083 [0.000, 0.208] | 2 / 22 / 0 | +0.083 [0.000, 0.208] |
| Zhu reuse vs screened | +0.952 [0.559, 1.379] | 32 / 19 / 8 | +1.147 [0.698, 1.630] |
| Zhu reuse vs open | +0.407 [0.153, 0.678] | 23 / 28 / 8 | +0.542 [0.237, 0.847] |

These descriptive intervals resample the same linked families 10,000 times without multiple-comparison correction. Strict transfer supports improvement over screened E6. Relative to open E6, the strict comparison is inconclusive and H goes slightly in the other direction. [All paired contrasts](../results/paired.csv) include graph and coverage interventions.

## Robustness to list length

Each cell gives M / H. The 67 earlier Zhu topics were reused for exploratory continuity only.

| View | Method | 5 | 15 | 30 |
|---|---|---|---|---|
| Full | Screened E6 | 0.362 / 0.462 | 0.548 / 0.758 | 0.626 / 0.950 |
| Full | Open E6 | 0.598 / 0.708 | 1.318 / 1.691 | 1.702 / 2.427 |
| Full | Final | 0.983 / 1.147 | 1.636 / 2.044 | 1.903 / 2.530 |
| Strict | Screened E6 | 0.208 / 0.208 | 0.292 / 0.333 | 0.417 / 0.542 |
| Strict | Open E6 | 0.333 / 0.375 | 0.917 / 1.083 | 1.167 / 1.583 |
| Strict | Final | 0.500 / 0.500 | 0.958 / 1.042 | 1.083 / 1.333 |
| Zhu reuse | Screened E6 | 0.528 / 0.613 | 1.037 / 1.172 | 1.435 / 1.672 |
| Zhu reuse | Open E6 | 0.743 / 0.811 | 1.582 / 1.777 | 2.257 / 2.627 |
| Zhu reuse | Final | 1.209 / 1.294 | 1.989 / 2.319 | 2.534 / 3.006 |

The strict advantage over open E6 reverses at 30. The small pool is a real limitation for long bibliographies. Full transfer's mean SPECTER2 distance is 0.087 for Final and 0.082 for open E6. BM25 has higher distance (0.100) but low matching (0.605). Semantic dispersion alone is a poor proxy for survey representation here.

## Additional diagnostics after lock

These checks were devised after reading evaluation results. They do not change the selected model. Values are M at 15. Unless stated, each variant retains the final reranking weights and 75-paper depth.

| Change | Dev | Full | Strict | Zhu reuse |
|---|---:|---:|---:|---:|
| Final | 1.226 | 1.636 | 0.958 | 1.989 |
| Only BM25 for candidates and relevance | 0.983 | 1.120 | 0.583 | 1.432 |
| Only MiniLM for candidates and relevance | 1.073 | 1.598 | 0.958 | 1.845 |
| Sort fused pool just by citations | 1.105 | 1.603 | 0.833 | 1.879 |
| Raw count instead of log | 1.016 | 1.426 | 0.792 | 1.811 |
| Log count at weight 1 | 1.178 | 1.530 | 0.958 | 1.972 |
| Same score at depth 200 | 1.307 | 1.773 | 0.875 | 1.972 |

Depth interacts with the graph signal. At weight two, the wider pool yields development U about 1.651, exceeding the locked 1.565 beyond the practical tolerance. The original depth choice used a year percentile. Replacing it with log counts reverses that ranking. The wider pool also increases full-transfer recall of candidates from 24.1% to 32.8%. After seeing these data it would be misleading to promote 200 as an independently validated winner. Keep the locked 75 and regard depth as unresolved for a future independent study. [Diagnostic means](../results/sensitivity.csv) and [topic rows](../results/sensitivity_detail.csv) document the interaction.

## Failure analysis

* On parameter-efficient fine-tuning (z70), Final matched five directions, open E6 two and screened E6 one. On optimizing LLM-based agents (z23), Final matched two against four for each E6 control. These are selected cases, with no claim of typicality.
* The [live example](../results/example.json) for “positional embeddings” promotes a length-extrapolation paper from candidate rank 38 to third place, but also surfaces graph and image embedding papers. An underspecified topic and citation preference can produce a mixed list.
* Across all transfer families the [exposure audit](../results/exposure.json) shows mean incoming core degree rising from 17.2 for text only to 60.3 for Final. Mean publication year falls from 2024.57 to 2023.57. The zero-degree share falls from 30.84% to 0.19%. Among the 15 known zero-degree reference instances, text-only found three and Final none. Of 1,089 positive-degree instances, text-only found 76 and Final 153. These last counts are pooled instances. The evidence is heavily tilted toward cited papers, and the loss for uncited work is material even though aggregate metrics rise.

[Transfer predictions](../results/external_ids.json) · [Transfer metrics](../results/external.csv) · [Exploratory predictions](../results/test_ids.json) · [Exploratory metrics](../results/test.csv)
