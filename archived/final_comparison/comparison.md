# Final comparison of E6 and five baselines

Final E6 led on direction matches and known-paper hits at 15 on all four existing panels. On full transfer it averaged 1.726 direction matches versus 1.036 for the strongest requested comparator, citation-only. The overlap-reduced view was closer. E6 averaged 0.833 against 0.625 for hybrid RRF, a difference of 0.208 with a paired 95% interval of [0.000, 0.417]. [Consolidated metrics](results/summary.csv) · [All paired comparisons](results/paired.csv)

## Evaluation contract

The corpus contains 130,855 eligible core papers. Use the archived topic strings, case-sensitive paper IDs, matched reference paths and family splits. Compare at 15 displayed papers and a candidate cap of 750. All systems filled both budgets on every query. Optional display grouping plays no role in scoring. Development informed method selection. The earlier test panel and both transfer views are exploratory. The overlap-reduced view is a subset of transfer.

| Panel | Queries | Queries with eligible references | Evaluable families |
|---|---:|---:|---:|
| Zhu development | 89 | 88 | 47 |
| Zhu earlier test | 67 | 65 | 59 |
| Zhang transfer | 72 | 71 | 55 |
| Zhang overlap-reduced view | 26 | 24 | 24 |

The primary metric counts **distinct survey paths matched to distinct recommended papers** via maximum bipartite matching. Hits counts recommended papers in the eligible reference list. Paper recall is hits divided by eligible references. Path breadth is the fraction of surviving reference paths with at least one retrieved representative. A multi-assigned paper can touch several paths for breadth and supply one match for the primary metric. Pool recall is the fraction of eligible reference papers among the first 750 candidates. Average over supported queries within each family, then weight families equally. All 89 + 67 + 72 original queries were processed or had scores or lists recovered from archives. Unsupported queries still count for fill. [Benchmark projections and grouping rules](../refine/reports/02_design.md) · [Query-level scores with provenance](results/query_metrics.csv)

## Recommendation quality at 15

| Panel | Method | Direction matches | Known hits | Paper recall | Path breadth | Pool recall |
|---|---|---:|---:|---:|---:|---:|
| Development | **Final E6** | **1.356** | **1.447** | **15.8%** | **22.8%** | 46.6% |
| | BM25 | 0.518 | 0.561 | 6.3% | 9.4% | 37.8% |
| | MiniLM | 0.671 | 0.693 | 10.6% | 14.7% | 45.6% |
| | Hybrid RRF | 0.695 | 0.740 | 8.3% | 11.7% | 46.6% |
| | Citation-only | 0.860 | 0.886 | 5.3% | 9.1% | 46.6% |
| | HiReview | 0.508 | 0.572 | 2.8% | 5.9% | 25.7% |
| Earlier test | **Final E6** | **2.065** | **2.438** | **21.8%** | **30.6%** | 55.4% |
| | BM25 | 0.845 | 0.895 | 10.9% | 16.1% | 46.0% |
| | MiniLM | 1.161 | 1.246 | 12.4% | 20.1% | 54.1% |
| | Hybrid RRF | 1.232 | 1.350 | 13.8% | 21.5% | 55.4% |
| | Citation-only | 1.297 | 1.500 | 8.1% | 13.7% | 55.4% |
| | HiReview | 0.497 | 0.497 | 2.6% | 5.8% | 31.5% |
| Full transfer | **Final E6** | **1.726** | **2.135** | **17.5%** | **26.3%** | 48.8% |
| | BM25 | 0.605 | 0.777 | 7.1% | 11.4% | 39.7% |
| | MiniLM | 0.880 | 0.998 | 8.4% | 15.4% | 46.1% |
| | Hybrid RRF | 0.908 | 1.114 | 9.7% | 15.5% | 48.8% |
| | Citation-only | 1.036 | 1.186 | 8.9% | 15.6% | 48.8% |
| | HiReview | 0.303 | 0.303 | 2.6% | 4.0% | 31.1% |
| Overlap-reduced | **Final E6** | **0.833** | **0.875** | **11.6%** | **20.5%** | 49.2% |
| | BM25 | 0.375 | 0.417 | 4.7% | 9.4% | 38.5% |
| | MiniLM | 0.583 | 0.625 | 6.1% | 12.5% | 44.8% |
| | Hybrid RRF | 0.625 | 0.708 | 9.4% | 16.1% | 49.2% |
| | Citation-only | 0.250 | 0.292 | 2.7% | 4.1% | 49.2% |
| | HiReview | 0.000 | 0.000 | 0.0% | 0.0% | 8.1% |

The main controlled comparison is within the same 750-paper pool. Relative to pure RRF, E6 gained 0.833 matches on the earlier test panel and 0.818 on full transfer. Relative to citation-only it gained 0.768 and 0.689. The citation-only control leads the simple baselines on those panels in raw matches and hits. On the overlap-reduced view RRF leads the baselines. A few highly cited papers can raise hit count while landing in surveys with large reference lists, where each hit contributes less to paper recall. [Paired estimates and family wins, ties and losses](results/paired.csv)

| E6 minus baseline, direction matches | Dev | Earlier test | Full transfer | Overlap-reduced |
|---|---:|---:|---:|---:|
| Hybrid RRF | +0.661 [0.447, 0.894] | +0.833 [0.508, 1.189] | +0.818 [0.576, 1.085] | +0.208 [0.000, 0.417] |
| Citation-only | +0.496 [0.183, 0.840] | +0.768 [0.322, 1.232] | +0.689 [0.336, 1.053] | +0.583 [0.250, 0.958] |
| HiReview | +0.848 [0.447, 1.252] | +1.568 [1.068, 2.110] | +1.423 [1.052, 1.797] | +0.833 [0.542, 1.167] |

Intervals are descriptive 95% percentile intervals from 10,000 paired family resamples with seed 61213. They are unadjusted for multiple comparisons. The overlap-reduced contrast with MiniLM also crosses zero. The earlier focus study showed a loss versus the old 75-candidate E6 on the overlap-reduced view. That comparison addresses a different question and remains relevant context. [Earlier E6 comparison](../focused/study.md)

**HiReview diagnostic.** The scoring implementation validated the directed indegrees against the frozen index and used 2,474,686 directed core edges to form a binary symmetric matrix with 4,936,800 nonzero entries. Across 72 transfer queries the retrieved top-15 lists contained only 40 distinct papers. Five papers, including *Deep Residual Learning for Image Recognition* and *Attention Is All You Need*, appeared for every topic. RRF returned 947 distinct papers and E6 returned 787. This confirms that the raw neighbor sum on our graph concentrates the top ranks heavily. It can accumulate positive signal from many weak matches around a citation hub. The observed deficit applies to this exact adaptation on a corpus-wide graph. The original HiReview evaluation uses a review-derived graph and different scoring conditions. The gap from our BM25 baseline also reflects title-only indexing versus title plus abstract. [Prediction frequency audit](results/hub_audit.json) · [Adaptation details](README.md)

## Computational costs

CPU measurements use transfer queries. Values show the median and 95th percentile in milliseconds. The new retrieval timings include scoring and creation of a 750-candidate prefix. They exclude encoding, artifact loading and metadata lookup. The archived selector timings include feature construction and sorting on cached candidates, with retrieval excluded. E6's archived query timing includes metadata, and the live figure also includes encoding. Runtime sessions and measured boundaries differ.

| Method | Measured stage | Queries | Median ms | P95 ms |
|---|---|---:|---:|---:|
| BM25 | Scoring and candidate retrieval | 72 | 29.16 | 47.25 |
| MiniLM | Cached-vector scoring and candidate retrieval | 72 | 37.48 | 41.42 |
| HiReview | Title scoring, one sparse graph multiplication, candidate retrieval | 72 | 48.68 | 59.27 |
| Hybrid RRF | Archived selector on saved hybrid pool | 71 | 0.150 | 0.228 |
| Citation-only | Archived selector on saved hybrid pool | 71 | 0.161 | 0.217 |
| Final E6 | Archived selector on saved hybrid pool | 71 | 0.150 | 0.227 |
| Final E6 | Archived retrieval, selector and metadata with cached query | 72 | 89.17 | 201.32 |
| Final E6 | Archived live query including encoding | 72 | 130.98 | 312.04 |
| MiniLM encoder | Archived query encoding | 72 | 19.40 | 38.63 |

Standalone end-to-end latency for RRF and citation-only is unavailable. Both reuse the same retrieval stages as E6. HiReview required about 4.56 s for title postings and 4.91 s for reading, checking and assembling the graph on CPU after copying the inputs locally. The graph costs one sparse edge pass per query plus lexical scoring and ranking. BM25 requires lexical postings and no query encoder. MiniLM needs a dense vector scan. RRF combines both score pipelines and sorts fused ranks. E6 and citation-only then sort up to 750 items using cached indegrees. [Timing data](results/costs.csv) · [Run metadata](results/run.json)

## Scope of the findings

Survey references provide partial judgments. An unlisted recommendation can be relevant. Direction matches measure agreement with these surveys. They do not certify novelty, scientific importance or reader usefulness. The corpus is static, so citations and papers can postdate particular source surveys. The overlap-reduced view limits shared evidence with prior Zhu data and still comes from the same transfer benchmark. The chosen depth and scoring in E6 were frozen before this baseline comparison and had been informed by earlier experiments and practical queries. The result supports reporting E6's measured gains with paired uncertainty and its weaker performance against pure relevance on some families. [Final configuration](../focused/results/lock.json)
