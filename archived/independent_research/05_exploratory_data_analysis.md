# 05 · How much of the structure is observable?

**The most useful result is a feasible, bounded test of overlapping directions.** In a direct-ID projection of 156 published surveys, 64 retain at least one paper in two distinct groups that each still contain another core paper. They supply 280 such survey–paper observations involving 230 distinct core IDs. This is enough to investigate the behavior, with substantial uncertainty about generalization. It is far smaller than the number of papers in the collection.

The [prior factual inspection](01_dataset_understanding.md) did not give the necessary cross-tabs or benchmark intersections. After identifying relevant public resources, I used Colab MCP with Drive mounted read-only. I counted records, examined coverage, and checked annotation structure. I ran no discovery, grouping, ranking, scoring or training procedure. All measurements below describe data.

## 1. What goes missing together?

| Venue | Core papers | Blank abstract | Empty reference array | No core target | No observed core citer | Internal / total outgoing observations |
|---|---:|---:|---:|---:|---:|---:|
| AAAI | 23,372 | 4 | 2,719 | 4,922 | 9,963 | 237,340 / 681,421 |
| CVPR | 22,753 | 0 | 560 | 1,254 | 3,092 | 612,110 / 1,180,820 |
| ECCV | 9,895 | 1,784 | 44 | 360 | 2,628 | 267,171 / 489,011 |
| ICCV | 9,487 | 2 | 42 | 145 | 1,036 | 263,252 / 501,674 |
| ICLR | 15,427 | 1 | 2,633 | 2,665 | 3,215 | 307,118 / 668,756 |
| ICML | 19,473 | 42 | 2,990 | 3,392 | 6,026 | 310,211 / 762,783 |
| JMLR | 3,448 | 2 | 599 | 980 | 954 | 25,347 / 143,196 |
| NeurIPS | 27,000 | 21 | 4,867 | 5,515 | 4,818 | 452,137 / 1,091,430 |
| **Total** | **130,855** | **1,856** | **14,454** | **19,233** | **31,732** | **2,474,686 / 5,519,091** |

* **Text.** ECCV accounts for 96.1% of all missing abstracts. Its gaps concentrate in 2010–2016 and 2026. Across nonblank abstracts the 5th, 25th, 50th, 75th, 95th and 99th percentiles of whitespace-delimited words are 106, 146, 172, 199, 241 and 273. Maximum 614. These are not transformer token counts. Only 84 core papers have both blank abstracts and empty reference arrays. Every one still has a title.
* **Identity.** NFKC normalization, case folding and joining Unicode word runs by spaces give 130,844 title keys. Eleven collisions involve 22 records. These are ambiguous pairs, not verified duplicate works. Among populated, stripped and case-folded external keys, seven DBLP values occur on multiple IDs. No repeated DOI, ArXiv or CorpusId value was found under this check. Version differences may evade all of these checks.
* **Time.** Annual paper counts from 2010 onward are 1,637, 1,605, 1,912, 1,904, 2,226, 2,530, 2,840, 3,632, 4,789, 6,461, 8,416, 9,734, 10,537, 13,889, 17,713, 22,167 and 18,863. In 2025, 4,895/22,167 have empty reference arrays. In partial 2026, 13,651/18,863 have no observed core citer. In 2010, 1,372/1,637 have no core target. Earlier sources have fewer in-window predecessors and recent targets less time to accrue links. These are plausible mechanisms. The observed counts cannot distinguish them from incomplete harvesting.
* **Fields.** Three labels are dedicated vision conferences. No label is ACL, EMNLP or NAACL. This creates an obvious risk for topics such as multi-hop QA even though NLP papers can appear in the eight venues. No field prevalence can be read directly from the venue table. ECCV and ICCV alternate in the observed series. Measure rates within comparable venues, consider two-year windows and mark partial years. Avoid field-growth estimates from pooled counts.

## 2. Which citation evidence is available?

| Target class | Distinct targets reached | Occurrences from C | Share | What follows |
|---|---:|---:|---:|---|
| Core | 99,123 | 2,474,686 | 44.84% | Direct relationships among eligible papers. |
| Outside catalogue | 277,741 | 2,686,964 | 48.68% | Every ID has at least two sources. These targets can link core bibliographies. |
| Uncatalogued | 357,441 | 357,441 | 6.48% | Every such ID has exactly one observed source. |
| Total | 734,305 | 5,519,091 | 100% | The target count excludes core papers never cited in the sample. |

Consequently **adding uncatalogued IDs cannot introduce another pair of distinct core papers with a shared target** on this snapshot. They can change row norms, bibliographic length and return probabilities. A purported gain from including them in ordinary unnormalized shared-reference counts would signal a bug, alias change or altered computation. By contrast, catalogued auxiliary IDs could help or hurt. Their texts were not used.

With direction ignored just for connectivity, the core graph has 8,276 components. Its largest contains 122,380 nodes (93.52%). There are 8,144 isolated papers. Directed density is about 0.0145% of possible non-self pairs. The top 1,309 core targets by observed indegree receive 867,480 edges (35.05%). The largest receives 21,304. Among internal edges, 7,949 point to a later recorded year and 140,482 connect records in the same year. Versions and date conventions may explain some of these. Enforcing a historical order by silently correcting dates would manufacture evidence.

The sum of d(d−1)/2 over auxiliary target degrees is 416,234,206. One degree-11,052 target contributes 61,067,826 (14.67%). Core targets contribute another 1,195,320,210. These are **pair contributions with multiplicity**, not unique edges. Directly materializing every co-reference pair is expensive and gives hubs disproportionate influence. Prefer sparse incidence and local diagnostics before any projected graph.

### Do links only duplicate title wording?

This is a descriptive sampling check. Python seed 20261212 selected 5,000 core sources uniformly without replacement among those with an internal edge. For each, sample one observed core target uniformly, then one different core non-target from the target’s same venue and year, excluding the source and all its recorded targets. All 5,000 had a control. Count common distinct normalized title words of length at least four, including common words. The source stays fixed.

| Relationship | Zero shared longer words | Median count | Mean count |
|---|---:|---:|---:|
| Recorded reference | 2,171 (43.42%) | 1 | 0.9862 |
| Matched non-edge | 4,175 (83.50%) | 0 | 0.1882 |

There is association and incomplete overlap. Titles can use different terms for related work. Background citations can also link different topics. Sampling weights sources equally, the controls are not confirmed negatives, and word counts capture neither semantics nor citation purpose. No inference about incremental retrieval quality follows. Such a claim needs the controlled comparisons in [11](11_baselines_and_experimental_design.md).

## 3. Are public organizations still evaluable inside this collection?

I checked both the [TaxoBench-CS release](https://github.com/zhukun1020/TaxoBench-CS/tree/main/data) from [Zhu et al.](https://aclanthology.org/2025.emnlp-main.788/) and the [TaxoBench release](https://github.com/KongLongGeFDU/TaxoBench) from [Zhang et al.](https://arxiv.org/abs/2601.12369v6). Units matter. One **instance** is one paper identity within one survey regardless of how many times that survey assigns it. A **path** is the complete sequence of headings that directly contains an assigned paper. Ancestors are not counted again. Repetition across surveys is retained.

| Observation | Zhu, exact paperId | Zhang, unique normalized core title candidate |
|---|---:|---:|
| Surveys | 156 | 72 |
| Inventory entries | 11,609 | 3,815 |
| Instances placed on a path | 10,922 | 3,815 |
| Distinct identities across surveys | 7,692 IDs | 3,044 raw title strings |
| Path assignments | 13,205 | 3,815 |
| Instances on multiple paths | 1,554 in 127 surveys | 0 |
| Instances linked to core | 2,697 (24.69%) | 1,104 (28.94% provisional) |
| Median within-survey linked fraction | 25% | 28.08% |
| Surveys with at least one link | 153 | 71 |
| Direct paths before → after requiring one linked member | 2,653 → 1,507 | 1,007 → 568 |
| Paths retaining at least two | 800 | 272 |
| Surveys with at least two such paths before merging identical sets | 115 | 56 |

**Zhu.** Walk every tree key against its paper index. Zero unknown leaves appeared. The 687 inventory entries with no direct path are outside the assignment denominator and remain separately logged. Of 10,922 placed instances, 5,867 are catalogued outside, 801 are uncatalogued references and 1,557 IDs are unseen. The 2,697 exact matches represent 1,605 distinct core IDs. Every direct link also had at least one matching key among DOI, ArXiv, DBLP and CorpusId pointing to that same unique core ID. Among nonmatches, 57 instances have a candidate under an external key. Keep them out of the strict analysis. A versioned alternate linkage policy could change coverage. No inferred merge here.

**Zhang.** Each released title was consistent between the inventory and assigned tree by within-survey set comparison. Without stable paper IDs in the public title/abstract fields, 1,104 titles select one local key and 2,711 are unresolved. No ambiguous local key was hit. Exact normalized wording can still identify a different version or work. Use this as a sensitivity source, never a verified ID test. Potential intersection with the Zhu sample includes 481 distinct core IDs, so cross-release validation is not automatically independent.

### A stricter test of overlap

Of the 2,697 matched Zhu instances, 413 in 100 surveys occupy multiple non-ancestral paths. A group consisting only of the paper itself provides little evidence for its relationship to peers. For an additional diagnostic, remove projected singletons and merge groups having identical projected member sets. Preserve the original paths in the ledger. This yields 794 distinct nonsingleton sets summed over surveys. Of 156 surveys, 139 have a shared pair, 114 retain at least two distinct such sets and **64 contain a genuine test case for multiple peer groups** under this rule. The stricter count is 280 instances, distinct from 413 raw multi-path instances. This subset is a diagnostic, never a replacement for reporting attrition.

Survey sizes after strict ID mapping are 0–1 papers for 6 surveys, 2–9 for 55, 10–49 for 87 and 50 or more for 8. Median 12.5 and maximum 107. For all 43,787 within-survey pairs there are 4,045 sharing a path and 39,742 without a common direct path. Both kinds occur in 136 surveys. Non-sharing means separated in this annotation only.

**What remains if neither group can contain the other?** A final read-only check verified the core and Zhu release digests and counted projected sets meeting this stronger condition. Require two groups containing the same paper and at least one member unique to each side. **232 instances involving 192 distinct core papers in 59 surveys** remain, falling to 51 instances in 24 surveys with the earlier-year restriction. This is about set inclusion after projection. Source headings can be non-ancestral while their surviving papers form nested sets. These counts establish the applicability of the question in [09](09_proposed_research_ideas.md), without testing any member assignment rule.

### A natural test of context sensitivity

Across 39,591 distinct core pairs, 3,414 occur in multiple surveys. **657 of those 3,414 pairs share a path in some surveys and do not in others.** That gives 1,224 contrasting instances distributed over 340 pairs of surveys and 104 surveys. The largest single contrast (69) is between [a survey on multimodal benchmarks](https://arxiv.org/abs/2408.08632) and [MME-Survey](https://arxiv.org/abs/2411.15296). These titles are related enough that divergent grouping could reflect granularity or author choices unrecoverable from a query. This is a stress test of context sensitivity, not proof of a learnable user intent. Keep the illustrated surveys in development if their examples inform choices.

### Time and selection sensitivity

Use the first two digits of each survey’s modern arXiv identifier as a coarse first-submission year. A core venue year precedes it for 1,282 linked instances, matches it for 1,082 and follows it for 333. Versions matter. The strict earlier-year sensitivity leaves 148 surveys with a match, 68 with two distinct nonsingleton sets and only 26 with evaluable overlap (70 instances). This is not a historical reconstruction. Source versions, citations added later and encoder training dates remain uncertain.

Benchmark-linked observations are especially rich. Zero of 2,697 lack an abstract, only 51 have an empty outgoing array and 36 have no observed citer. ICLR, NeurIPS and ICML contribute 852, 831 and 383 instances. 140 of the 156 source identifiers date to 2023–24. Performance on these sets cannot establish behavior on missing abstracts, isolated or emerging papers. There are 490 IDs shared by multiple surveys, one appearing 17 times. Joining surveys that share even one mapped core paper puts 138 in a single component. A naive random split leaks paper identities. A strict component split would be severely imbalanced.

## Evidence and reproducibility

[Diagnostic code](evidence/diagnostics.py) consolidates the executed Colab cells, omitting schema previews and mount setup. [Recorded observations](evidence/observations.json) preserve counts, full venue-by-year series, cross-tabs, environment versions and SHA-256 values of three inputs and two public downloads. Colab used Python 3.13.18, SciPy 1.16.3 and NumPy 2.4.6. Use the same files and ordering for reproduction. The release links track branches. The commit lookup returned HTTP 429, so treat byte hashes as the version check and stop on mismatch. Do not redistribute abstracts or benchmark files. The diagnostic uses no outside catalogue metadata beyond IDs and sends no local IDs to the benchmark hosts.
